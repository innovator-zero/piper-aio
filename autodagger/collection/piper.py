"""AutoDAgger-specific extensions of Piper's ROS and recording interfaces."""

import math

import rospy

from inference.utils import InferenceDataRecorder
from ros_operator import RosOperator


class AutoDAggerRecorder(InferenceDataRecorder):
    """The collector calls save_episode only for confirmed Teacher recoveries."""

    def wait_save_choice(self):
        if (
            not self.collect_labels
            or self.collect_labels[0] != "rollout"
            or self.collect_labels[-1] != "teacher"
        ):
            print("Discarding attempt without a Student prefix and a Teacher recovery")
            return "q"
        return "s"


class AutoDAggerRosOperator(RosOperator):
    def stop_follower_arms(self):
        """Immediately command both follower arms to hold their latest positions."""
        try:
            left_positions = list(self.follower_left_arm_queue[-1].position)
            right_positions = list(self.follower_right_arm_queue[-1].position)
        except IndexError:
            rospy.logerr("Cannot issue hold command: follower arm queues are empty")
            return False
        for positions in (left_positions, right_positions):
            if len(positions) != 7 or not all(map(math.isfinite, positions)):
                rospy.logerr("Cannot issue hold command: invalid follower joint positions")
                return False

        for _ in range(3):
            self.follower_arm_publish(left_positions, right_positions)
            rospy.sleep(0.02)
        rospy.loginfo("Requested a hold at the latest follower joint positions")
        return True
