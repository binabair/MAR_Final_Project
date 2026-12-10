import rclpy
import time
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from ultralytics import YOLO

class DetectPerson(Node):

    def __init__(self):
        super().__init__('detect_person')
        self.bridge = CvBridge()

        self.model = YOLO('/home/calpoly/gobilda/yolo_models/yolo26n.pt')
        # The latest depth message received from the camera.
        self.latest_depth_msg = None
        self.latest_depth_received_at = None
        self.declare_parameter('depth_aligned', True)

        # Distance we want to maintain from the person, in meters.
        self.desired_distance = 0.3
        self.max_follow_distance = 2.5
        self.distance_deadband = 0.1

        # Maximum speeds for the follow suggestion.
        self.max_forward_speed = 0.25
        # I did this down below to keep it all together self.max_turn_rate = 0.5

        # Camera-only fallback: use the detected person's image height
        # when stereo depth cannot be matched to the RGB image.
        self.target_box_height_fraction = 0.55
        self.box_height_deadband = 0.07
        self.box_height_gain = 0.5

        # These control how strongly the robot responds to error.
        # They are starting values that will need testing.
        self.distance_gain = 0.4
        self.max_turn_rate = 0.9
        self.turn_gain = 1.5
        self.turn_deadband = 0.05
        self.hard_turn_threshold = 0.25

        # Maximum time difference between RGB and depth timestamps.
        self.max_image_time_difference = 0.1

        # Do not use a depth frame that has been sitting in this node
        # for longer than this.
        self.max_depth_age = 0.5

        # Find the class number associated with "person".
        self.person_class = next(
            class_id
            for class_id, name in self.model.names.items()
            if name == 'person'
        )

        self.img_sub = self.create_subscription(
            Image,
            '/oakd/rgb/image_rect',
            self.image_callback,
            qos_profile_sensor_data
            )

        self.depth_sub = self.create_subscription(
            Image,
            '/oakd/stereo/image_raw',
            self.depth_callback,
            qos_profile_sensor_data
        )   

        self.follow_pub = self.create_publisher(
            TwistStamped,
            '/follow_cmd_vel',
            10
        )

        self.debug_pub = self.create_publisher(
            Image,
            '/person_debug/image',
            10
        )        

        self.get_logger().info('Person detection node started')


    def image_callback(self, msg):
        """
        Detect the person and publish a follow-command suggestion.
        """

        # Start with a zero command. Unless all checks succeed,
        # the FSM will receive a stop suggestion.
        command = self.make_empty_command()

        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

        except CvBridgeError as error:
            self.get_logger().error(
                f'RGB image conversion failed: {error}'
            )
            self.follow_pub.publish(command)
            return

        # Capture the currently available depth frame before running
        # inference. Check its timestamp against this RGB message later.
        depth_msg = self.latest_depth_msg
        depth_received_at = self.latest_depth_received_at

        try:
            results = self.model.predict(
                image,
                classes=[self.person_class],
                conf=0.5,
                imgsz=320,
                verbose=False
            )

        except Exception as error:
            self.get_logger().error(f'YOLO inference failed: {error}')
            self.follow_pub.publish(command)
            return

        boxes = results[0].boxes

        # Draw YOLO's detected boxes and labels onto the image.
        debug_image = results[0].plot()

        # Convert the annotated OpenCV image back to a ROS Image message.
        debug_msg = self.bridge.cv2_to_imgmsg(
            debug_image,
            encoding='bgr8'
        )

        # Keep the camera image's timestamp and frame ID.
        debug_msg.header = msg.header

        # Publish the annotated image for Foxglove.
        self.debug_pub.publish(debug_msg)



        if len(boxes) == 0:
            # No person: publish the zero command.
            self.follow_pub.publish(command)
            return

        # Choose the detection with the highest confidence.
        best_index = int(boxes.conf.argmax().item())

        x_min, y_min, x_max, y_max = (
            int(value)
            for value in boxes.xyxy[best_index].cpu().tolist()
        )

        person_box = (x_min, y_min, x_max, y_max)

        # Calculate position relative to the image center.
        person_center_x = (x_min + x_max) / 2.0
        image_center_x = image.shape[1] / 2.0

        # Approximately -1 at the left edge and +1 at the right edge.
        horizontal_error = (
            (person_center_x - image_center_x) / image_center_x
        )

        distance = self.get_person_distance(
            rgb_msg=msg,
            rgb_image=image,
            depth_msg=depth_msg,
            depth_received_at=depth_received_at,
            person_box=person_box
        )

        # A valid depth result beyond the permitted range is treated as lost.
        if distance is not None and distance > self.max_follow_distance:
            self.follow_pub.publish(command)
            self.get_logger().info(
                f'Person is {distance:.2f} m away, outside the '
                f'{self.max_follow_distance:.1f} m follow range.'
            )
            return

        # Prefer actual stereo depth when it is available.
        if distance is not None:
            distance_error = distance - self.desired_distance

            # Drive only when the person is farther away than desired.
            if distance_error > self.distance_deadband:
                command.twist.linear.x = min(
                    self.distance_gain * distance_error,
                    self.max_forward_speed
                )

            range_source = f'depth={distance:.2f} m'

        else:
            # RGB-only fallback:
            # A smaller detected person is usually farther away; a larger
            # person is closer. This keeps following functional even when
            # RGB and stereo-depth images are not aligned.
            box_height_fraction = (
                (y_max - y_min) / float(image.shape[0])
            )

            size_error = (
                self.target_box_height_fraction - box_height_fraction
            )

            # Move forward only when the person appears smaller than target.
            # Never reverse based solely on RGB image size.
            if size_error > self.box_height_deadband:
                command.twist.linear.x = min(
                    self.box_height_gain * size_error,
                    self.max_forward_speed
                )

            range_source = (
                f'RGB fallback; box height='
                f'{box_height_fraction:.2f}'
            )

        # Steer toward the person using their horizontal image position.
        if abs(horizontal_error) > self.turn_deadband:
            # Person right of center -> negative angular.z -> turn right.
            # Person left of center -> positive angular.z -> turn left.
            turn = -self.turn_gain * horizontal_error

            command.twist.angular.z = max(
                -self.max_turn_rate,
                min(turn, self.max_turn_rate)
            )

            # Turn in place if the person is far off-center. Otherwise,
            # slow forward travel while making a gentler steering correction.
            if abs(horizontal_error) > self.hard_turn_threshold:
                command.twist.linear.x = 0.0
            else:
                command.twist.linear.x *= 0.4

        # Refresh the timestamp right before publishing.
        command.header.stamp = self.get_clock().now().to_msg()


        self.follow_pub.publish(command)

        self.get_logger().info(
            f'Person follow: {range_source}; '
            f'horizontal error: {horizontal_error:.2f}; '
            f'forward: {command.twist.linear.x:.2f}; '
            f'turn: {command.twist.angular.z:.2f}'
        )
        


    def depth_callback(self, msg):
        # Called when a new stereo image arrives.
        self.latest_depth_msg = msg
        self.latest_depth_received_at = time.monotonic()


    def get_person_distance(self, rgb_msg, rgb_image, depth_msg, depth_received_at, person_box):
        """
        Return the person's estimated distance in meters.

        Return None if depth cannot be used reliably.
        """

        if not self.get_parameter('depth_aligned').value:
            return None

        if depth_msg is None or depth_received_at is None:
            return None

        # Do not use old depth data.
        if time.monotonic() - depth_received_at > self.max_depth_age:
            return None

        rgb_time = (
            rgb_msg.header.stamp.sec
            + rgb_msg.header.stamp.nanosec / 1_000_000_000
        )

        depth_time = (
            depth_msg.header.stamp.sec
            + depth_msg.header.stamp.nanosec / 1_000_000_000
        )

        # Reject missing timestamps and images captured too far apart.
        if rgb_time == 0 or depth_time == 0:
            return None

        if abs(rgb_time - depth_time) > self.max_image_time_difference:
            return None

        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding='passthrough'
            )

        except CvBridgeError as error:
            self.get_logger().error(
                f'Depth conversion failed: {error}'
            )
            return None

        # This code needs aligned images with matching dimensions.
        # Matching dimensions alone do not prove alignment.
        if depth_image.shape[:2] != rgb_image.shape[:2]:
            return None

        x_min, y_min, x_max, y_max = person_box

        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        height, width = depth_image.shape[:2]
        half_size = 5

        left = max(0, center_x - half_size)
        right = min(width, center_x + half_size + 1)

        top = max(0, center_y - half_size)
        bottom = min(height, center_y + half_size + 1)

        depth_region = depth_image[top:bottom, left:right]

        # Ignore invalid values.
        valid_depths = depth_region[
            np.isfinite(depth_region) & (depth_region > 0)
        ]

        if valid_depths.size == 0:
            return None

        median_depth = float(np.median(valid_depths))

        # Verify these units against your OAK-D driver configuration.
        if depth_msg.encoding == '16UC1':
            return median_depth / 1000.0

        if depth_msg.encoding == '32FC1':
            return median_depth

        return None

    def make_empty_command(self):
        """
        Create a TwistStamped with zero linear and angular velocity.
        """
        command = TwistStamped()

        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = 'base_link'

        return command



def main(args=None):
    rclpy.init(args=args)
    node = DetectPerson()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        # Send a final zero suggestion when shutting down.
        node.follow_pub.publish(node.make_empty_command())

        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()