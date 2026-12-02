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
            10
        )   


    def image_callback(self, msg):
        # Called when a new RGB image arrives.
        self.get_logger().info('Received an RGB image')

    def depth_callback(self, msg):
        # Called when a new stereo image arrives.
        self.get_logger().info('Received a stereo image')