#!/usr/bin/env python3
"""This is the main FSM to control the robot based upon the hand gestures it recieves.

TO DO: work to integrate the follower that Sabina is working on to allow the robot to follow, this should be fairly simple.
 
Note, this doc is set up to sim so it will run in foxglove to see if it actually works correctly, then in 
line 34 you can turn the motion on so the little jit can move around but until then he will not be able to move.


"""

import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from std_msgs.msg import String


class PIMP(Node):
    VALID_GESTURES = {"NONE", "STOP", "FORWARD", "REVERSE", "TURN", "FOLLOW",}
    
    #topics to help with the foxclove sim
    def __init__(self):
        super().__init__("PIMP")

        self.declare_parameter("gesture_topic", "/hand_gesture_raw")
        self.declare_parameter("follow_command_topic", "/follow_cmd_vel")
        self.declare_parameter("preview_topic", "/gesture_command_preview")
        self.declare_parameter("cmd_vel_topic", "/gobilda/cmd_vel")
        self.declare_parameter("state_topic", "/gesture_state")

        # this is the on of switch for the little jit, make it true if you want him to move
        self.declare_parameter("enable_motion", True)

        self.declare_parameter("gesture_stable_seconds", 0.6)
        self.declare_parameter("release_seconds", 0.4)
        self.declare_parameter("input_timeout_seconds", 3.0)

        self.declare_parameter("action_seconds", 0.8)
        self.declare_parameter("forward_speed", 0.12)
        self.declare_parameter("reverse_speed", -0.10)
        self.declare_parameter("turn_rate", 0.50)

        self.enable_motion = bool(
            self.get_parameter("enable_motion").value
        )

        self.gesture_stable_seconds = float(
            self.get_parameter("gesture_stable_seconds").value
        )

        self.release_seconds = float(
            self.get_parameter("release_seconds").value
        )

        self.input_timeout_seconds = float(
            self.get_parameter("input_timeout_seconds").value
        )

        self.action_seconds = float(
            self.get_parameter("action_seconds").value
        )

        self.forward_speed = float(
            self.get_parameter("forward_speed").value
        )

        self.reverse_speed = float(
            self.get_parameter("reverse_speed").value
        )

        self.turn_rate = float(
            self.get_parameter("turn_rate").value
        )

        self.raw_gesture = "NONE"
        self.gesture_changed_time = time.monotonic()
        self.last_gesture_time = None

        # The robot starts stopped.
        self.mode = "HOLD"
        self.action_name = "STARTUP HOLD"
        self.action_end_time = None

        # Prevent one held hand command from repeating continuously.
        self.command_armed = False

        # latest command from camera.
        self.follow_command = None
        self.last_follow_time = None

        self.gesture_sub = self.create_subscription(
            String,
            self.get_parameter("gesture_topic").value,
            self.gesture_callback,
            10,
        )

        self.follow_sub = self.create_subscription(
            TwistStamped,
            self.get_parameter("follow_command_topic").value,
            self.follow_callback,
            10,
        )

        self.preview_pub = self.create_publisher(
            TwistStamped,
            self.get_parameter("preview_topic").value,
            10,
        )

        self.cmd_pub = self.create_publisher(
            TwistStamped,
            self.get_parameter("cmd_vel_topic").value,
            10,
        )

        self.state_pub = self.create_publisher(
            String,
            self.get_parameter("state_topic").value,
            10,
        )

        self.timer = self.create_timer(0.1, self.control_loop)

        mode_text = "REAL MOTION ENABLED" if self.enable_motion else "DRY RUN"
        self.get_logger().info(f"Gesture supervisor started: {mode_text}")

    def gesture_callback(self, message):
        gesture = message.data.strip().upper()

        if gesture not in self.VALID_GESTURES:
            gesture = "NONE"

        now = time.monotonic()

        if gesture != self.raw_gesture:
            self.raw_gesture = gesture
            self.gesture_changed_time = now

        self.last_gesture_time = now

    def follow_callback(self, message):
        """Receive the future camera follows desired command."""
        self.follow_command = message
        self.last_follow_time = time.monotonic()

    def stable_gesture(self, gesture, now):
        return (
            self.raw_gesture == gesture
            and now - self.gesture_changed_time
            >= self.gesture_stable_seconds
        )

    def set_hold(self, reason):
        self.mode = "HOLD"
        self.action_name = reason
        self.action_end_time = None

    def start_action(self, action_name, now):
        self.mode = "EXECUTE_COMMAND"
        self.action_name = action_name
        self.action_end_time = now + self.action_seconds
        self.command_armed = False

    def start_held_action(self, action_name):
        """Enter a manual command that remains active while held."""
        self.mode = "MANUAL_HELD"
        self.action_name = action_name
        self.action_end_time = None

    def make_empty_command(self):
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = "base_link"
        return command

    def calculate_command(self, now):
        command = self.make_empty_command()

        # Manual commands require fresh gesture input. FOLLOW is latched:
        # once selected, it continues after the hand leaves the camera view.
        # The person-follow node is still responsible for publishing a zero
        # command if it loses the person.
        if (
            self.mode != "FOLLOW"
            and (
                self.last_gesture_time is None
                or now - self.last_gesture_time
                > self.input_timeout_seconds
            )
        ):
            self.set_hold("GESTURE INPUT LOST")
            return command

        # A closed fist is immediate and bypasses debounce.
        if self.raw_gesture == "STOP":
            self.set_hold("STOP")
            return command

        # A neutral/no-hand period re-arms the next manual command.
        if (
            self.raw_gesture == "NONE"
            and now - self.gesture_changed_time >= self.release_seconds
        ):
            self.command_armed = True

        if self.mode == "HOLD":
            if self.stable_gesture("FOLLOW", now):
                self.mode = "FOLLOW"
                self.action_name = "FOLLOW"

            elif self.stable_gesture("FORWARD", now):
                self.start_held_action("FORWARD")

            elif self.stable_gesture("REVERSE", now):
                self.start_held_action("REVERSE")

            elif self.stable_gesture("TURN", now):
                self.start_held_action("TURN")

            return command

        if self.mode == "FOLLOW":
            # A manual gesture overrides following.
            if self.stable_gesture("FORWARD", now):
                self.start_held_action("FORWARD")
                return command

            if self.stable_gesture("REVERSE", now):
                self.start_held_action("REVERSE")
                return command

            if self.stable_gesture("TURN", now):
                self.start_held_action("TURN")
                return command

            if (
                self.follow_command is not None
                and now - self.last_follow_time
                <= self.input_timeout_seconds
            ):
                command.twist = self.follow_command.twist
            else:
                self.set_hold("FOLLOW INPUT LOST")

            return command

        if self.mode == "MANUAL_HELD":
            # Ignore a very brief "NONE" caused by one missed camera frame.
            gesture_dropped_briefly = (
                self.raw_gesture == "NONE"
                and now - self.gesture_changed_time <= self.release_seconds
            )

            # Releasing the gesture or changing to another gesture stops motion.
            if (
                self.raw_gesture != self.action_name
                and not gesture_dropped_briefly
            ):
                self.set_hold("MANUAL GESTURE RELEASED")
                return command

            if self.action_name == "FORWARD":
                command.twist.linear.x = self.forward_speed

            elif self.action_name == "REVERSE":
                command.twist.linear.x = self.reverse_speed

            elif self.action_name == "TURN":
                command.twist.angular.z = self.turn_rate

            return command

        self.set_hold("UNKNOWN STATE")
        return command

    def control_loop(self):
        now = time.monotonic()
        command = self.calculate_command(now)

        # Always publish preview data for Foxglove.
        self.preview_pub.publish(command)

        # Only publish to the actual robot after dry-run testing is complete.
        if self.enable_motion:
            self.cmd_pub.publish(command)

        state = (
            f"mode={self.mode}; "
            f"gesture={self.raw_gesture}; "
            f"action={self.action_name}"
        )

        self.state_pub.publish(String(data=state))

    def stop_robot(self):
        if self.enable_motion:
            self.cmd_pub.publish(self.make_empty_command())


def main(args=None):
    rclpy.init(args=args)
    node = PIMP()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()