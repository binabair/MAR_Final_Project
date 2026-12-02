#!/usr/bin/env python3
"""
Hand detection model made by JB
Plan is to have a hold state typically and then a state for each hand gesture. The hand gestures will work as follows:

Closed fist: Stop and stay until further instructions
2 finger: Move forward
3 finger: Move backwards
4 fingers: Spin in a circle
5 finger or open palm: Resume normal following operation

Added the correct dependencies to the package.xml file needed 
also installed mediapipe with a pip instal onto the rover as that is needed to detect hand gestures from the Oak-D camera

Publishes:
  /hand_gesture_raw  - STOP, FORWARD, REVERSE, TURN, FOLLOW, or NONE
  /hand_debug/image  - camera image with hand landmarks and detected command
"""
import math
import cv2
import mediapipe as mp
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class HandJobs(Node):
    def __init__(self):
        super().__init__("hand_jobs")

        self.declare_parameter("image_topic", "/oakd/rgb/image_rect")
        self.declare_parameter("gesture_topic", "/hand_gesture_raw")
        self.declare_parameter("debug_image_topic", "/hand_debug/image")
        self.declare_parameter("min_hand_area", 0.02)

        self.min_hand_area = float(
            self.get_parameter("min_hand_area").value
        )

        self.bridge = CvBridge()

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.60,
        )

        self.gesture_pub = self.create_publisher(
            String,
            self.get_parameter("gesture_topic").value,
            10,
        )

        self.debug_pub = self.create_publisher(
            Image,
            self.get_parameter("debug_image_topic").value,
            10,
        )

        self.image_sub = self.create_subscription(
            Image,
            self.get_parameter("image_topic").value,
            self.image_callback,
            10,
        )

        self.get_logger().info("Hand detector started.")

    @staticmethod
    def angle_degrees(point_a, point_b, point_c):
        """Return the angle at point_b between point_a and point_c."""
        vector_a = (point_a.x - point_b.x, point_a.y - point_b.y)
        vector_c = (point_c.x - point_b.x, point_c.y - point_b.y)

        length_a = math.hypot(*vector_a)
        length_c = math.hypot(*vector_c)

        if length_a == 0.0 or length_c == 0.0:
            return 0.0

        cosine = (
            vector_a[0] * vector_c[0]
            + vector_a[1] * vector_c[1]
        ) / (length_a * length_c)

        cosine = max(-1.0, min(1.0, cosine))
        return math.degrees(math.acos(cosine))

    @staticmethod
    def hand_area(landmarks):
        """Approximate normalized hand area to reject distant tiny hands."""
        xs = [landmark.x for landmark in landmarks]
        ys = [landmark.y for landmark in landmarks]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    def count_fingers(self, landmarks):
        """Count extended fingers using joint angles."""

        # index, middle, ring, pinky:
        # (knuckle/MCP, middle/PIP joint, fingertip)
        finger_chains = (
            (5, 6, 8),
            (9, 10, 12),
            (13, 14, 16),
            (17, 18, 20),
        )

        count = 0

        for mcp, pip, tip in finger_chains:
            angle = self.angle_degrees(
                landmarks[mcp],
                landmarks[pip],
                landmarks[tip],
            )

            # A straight finger creates an angle near 180 degrees.
            if angle > 155.0:
                count += 1

        # Thumb bends sideways, so it uses its own joint chain.
        thumb_angle = self.angle_degrees(
            landmarks[1],
            landmarks[2],
            landmarks[4],
        )

        if thumb_angle > 145.0:
            count += 1

        return count

    @staticmethod
    def gesture_from_count(finger_count):
        """Convert a finger count into the group command."""
        gestures = {
            0: "STOP",
            2: "FORWARD",
            3: "REVERSE",
            4: "TURN",
            5: "FOLLOW",
        }

        return gestures.get(finger_count, "NONE")

    def image_callback(self, image_msg):
        try:
            bgr_image = self.bridge.imgmsg_to_cv2(
                image_msg,
                desired_encoding="bgr8",
            )
        except CvBridgeError as exc:
            self.get_logger().error(f"Could not convert camera image: {exc}")
            return

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb_image)

        gesture = "NONE"
        label = "No hand"

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            landmarks = hand_landmarks.landmark

            if self.hand_area(landmarks) >= self.min_hand_area:
                finger_count = self.count_fingers(landmarks)
                gesture = self.gesture_from_count(finger_count)
                label = f"{gesture}: {finger_count} fingers"
            else:
                label = "Hand too far away"

            self.mp_drawing.draw_landmarks(
                bgr_image,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )

        text_color = (0, 220, 0) if gesture != "NONE" else (0, 165, 255)

        cv2.putText(
            bgr_image,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            text_color,
            2,
            cv2.LINE_AA,
        )

        self.gesture_pub.publish(String(data=gesture))

        debug_image = self.bridge.cv2_to_imgmsg(
            bgr_image,
            encoding="bgr8",
        )
        debug_image.header = image_msg.header
        self.debug_pub.publish(debug_image)

    def destroy_node(self):
        self.hands.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandJobs()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()