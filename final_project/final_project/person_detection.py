import rclpy
from rclpy.node import Node
import math

# We have to use the geometry_msgs/msg/Twist to control robots
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import String, Int32

class DetectPerson(Node):

    def __init__(self):
        super().__init__('Detect')

        self.img_sub = self.create_subscription(
            Image,
            '/oakd/rgb/image_raw',
            self.image_callback,
            10)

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