import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import String, Int32
from cv_bridge import CvBridge, CvBridgeError
from ultralytics import YOLO

class DetectPerson(Node):

    def __init__(self):
        super().__init__('detect_person')
        self.bridge = CvBridge()

        self.model = YOLO('/home/calpoly/gobilda/yolo_models/yolo26n.pt')

        # Find the class number associated with "person".
        self.person_class = next(
            class_id
            for class_id, name in self.model.names.items()
            if name == 'person'
        )

        self.img_sub = self.create_subscription(
            Image,
            '/oakd/rgb/image_raw',
            self.image_callback,
            qos_profile_sensor_data
            )

        self.depth_sub = self.create_subscription(
            Image,
            '/oakd/stereo/image_raw',
            self.depth_callback,
            qos_profile_sensor_data
        )   


    def image_callback(self, msg):
        # Convert the ROS Image message into an OpenCV image.
        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
        except CvBridgeError as error:
            self.get_logger().error(f'Image conversion failed: {error}')
            return

        # Run the model on the image and only look for people.
        results = self.model.predict(
            image,
            classes=[self.person_class],
            conf=0.5,
            device=0,
            verbose=False
        )

        # Get the bounding boxes for this image.
        boxes = results[0].boxes

        if len(boxes) == 0:
            self.get_logger().info('No person detected')
            return

        # For now, choose the detection with the highest confidence.
        best_index = int(boxes.conf.argmax().item())

        # Get the four corners of the bounding box.
        x_min, y_min, x_max, y_max = (
            int(value)
            for value in boxes.xyxy[best_index].cpu().tolist()
        )

        # Find the center of the person and the center of the image.
        person_center_x = (x_min + x_max) // 2
        image_center_x = image.shape[1] // 2

        # Negative = person is left; positive = person is right.
        horizontal_error = person_center_x - image_center_x

        self.get_logger().info(
            f'Person detected! '
            f'Box: ({x_min}, {y_min}) to ({x_max}, {y_max}); '
            f'Horizontal error: {horizontal_error} pixels'
        )


    def depth_callback(self, msg):
        # Called when a new stereo image arrives.
        self.get_logger().info('Received a stereo image')


def main(args=None):
    rclpy.init(args=args)
    node = DetectPerson()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()