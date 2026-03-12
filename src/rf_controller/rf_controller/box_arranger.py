#note to self this is where all the magic happens dont get lost in all the files :) + test commit
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from pymoveit2 import GripperInterface, MoveIt2
from pymoveit2.robots import franka as franka_robot


class BoxArranger(Node):
    def __init__(self):
        super().__init__('box_arranger')
        self.get_logger().info('Box arranger node started')

        self.callback_group = ReentrantCallbackGroup()

        self.moveit2 = MoveIt2(
            node=self,
            joint_names=franka_robot.joint_names(),
            base_link_name=franka_robot.base_link_name(),
            end_effector_name=franka_robot.end_effector_name(),
            group_name=franka_robot.MOVE_GROUP_ARM,
            callback_group=self.callback_group,
        )

        self.gripper = GripperInterface(
            node=self,
            gripper_joint_names=franka_robot.gripper_joint_names(),
            open_gripper_joint_positions=franka_robot.OPEN_GRIPPER_JOINT_POSITIONS,
            closed_gripper_joint_positions=franka_robot.CLOSED_GRIPPER_JOINT_POSITIONS,
            gripper_group_name=franka_robot.MOVE_GROUP_GRIPPER,
            callback_group=self.callback_group,
            gripper_command_action_name='fr3_gripper/gripper_action_controller/gripper_cmd',
        )

        self.box_names = ['box1', 'box2', 'box3', 'box4', 'box5', 'box6']
        self.box_poses = {name: None for name in self.box_names}
        self.pose_logged = {name: False for name in self.box_names}

        self.sequence_started = False
        self.sequence_finished = False

        self.smiley_targets = {
            'box1': (0.000, 0.180, 0.025),
            'box2': (0.180, 0.180, 0.025),
            'box3': (-0.080, -0.020, 0.025),
            'box4': (0.260, -0.020, 0.025),
            'box5': (0.060, -0.100, 0.025),
            'box6': (0.120, -0.100, 0.025),
        }

        self.pose_subscriptions = []
        for name in self.box_names:
            sub = self.create_subscription(
                PoseStamped,
                f'/model/{name}/pose',
                self.make_box_callback(name),
                10,
            )
            self.pose_subscriptions.append(sub)

        self.get_logger().info('MoveIt2 interface created')
        self.get_logger().info('Subscribed to box1-box6 pose topics')

        self.create_timer(0.5, self.check_box_poses)

    def make_box_callback(self, box_name):
        def callback(msg):
            self.box_poses[box_name] = msg.pose

            if not self.pose_logged[box_name]:
                p = msg.pose.position
                self.get_logger().info(
                    f'{box_name} pose received: x={p.x:.3f}, y={p.y:.3f}, z={p.z:.3f}'
                )
                self.pose_logged[box_name] = True

        return callback

    def all_box_poses_received(self):
        return all(self.box_poses[name] is not None for name in self.box_names)

    def check_box_poses(self):
        if self.sequence_started or not self.all_box_poses_received():
            return

        self.sequence_started = True
        self.log_box_assignments()
        threading.Thread(target=self.arrange_boxes, daemon=True).start()

    def log_box_assignments(self):
        self.get_logger().info('All 6 box poses received')

        for name in self.box_names:
            pose = self.box_poses[name]
            target = self.smiley_targets[name]
            self.get_logger().info(
                f'{name}: current=({pose.position.x:.3f}, {pose.position.y:.3f}, {pose.position.z:.3f}) '
                f'-> target=({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})'
            )

    def move_to_pose(self, x, y, z, qx=1.0, qy=0.0, qz=0.0, qw=0.0):
        self.get_logger().info(f'Moving to pose x={x:.3f}, y={y:.3f}, z={z:.3f}')
        self.moveit2.move_to_pose(
            position=(x, y, z),
            quat_xyzw=(qx, qy, qz, qw),
            target_link=franka_robot.end_effector_name(),
            frame_id=franka_robot.base_link_name(),
        )
        self.moveit2.wait_until_executed()

    def open_gripper(self):
        self.get_logger().info('Opening gripper')
        self.gripper.open()
        self.gripper.wait_until_executed()

    def close_gripper(self):
        self.get_logger().info('Closing gripper')
        self.gripper.close()
        self.gripper.wait_until_executed()

    def pick_box(self, box_name):
        pose = self.box_poses[box_name]
        x = pose.position.x
        y = pose.position.y
        z = pose.position.z

        above_z = z + 0.12
        grasp_z = z + 0.005

        self.get_logger().info(f'Picking {box_name}')
        self.get_logger().info(
            f'{box_name} heights: box_z={z:.3f}, above_z={above_z:.3f}, grasp_z={grasp_z:.3f}'
        )

        self.move_to_pose(x, y, above_z)
        time.sleep(0.5)
        self.move_to_pose(x, y, grasp_z)
        time.sleep(0.5)
        self.close_gripper()
        time.sleep(1.0)
        self.move_to_pose(x, y, above_z)
        time.sleep(0.5)

    def place_box(self, box_name):
        target_x, target_y, target_z = self.smiley_targets[box_name]

        above_z = target_z + 0.12
        place_z = target_z + 0.005

        self.get_logger().info(f'Placing {box_name}')
        self.get_logger().info(
            f'{box_name} place heights: target_z={target_z:.3f}, above_z={above_z:.3f}, place_z={place_z:.3f}'
        )

        self.move_to_pose(target_x, target_y, above_z)
        time.sleep(0.5)
        self.move_to_pose(target_x, target_y, place_z)
        time.sleep(0.5)
        self.open_gripper()
        time.sleep(1.0)
        self.move_to_pose(target_x, target_y, above_z)
        time.sleep(0.5)

    def move_to_home_pose(self):
        self.move_to_pose(0.35, 0.0, 0.45)
        time.sleep(0.5)

    def arrange_boxes(self):
        try:
            self.get_logger().info('Waiting 2 seconds before starting arrangement')
            time.sleep(2.0)

            self.open_gripper()
            time.sleep(1.0)
            self.move_to_home_pose()

            for box_name in self.box_names:
                self.pick_box(box_name)
                self.place_box(box_name)
                self.move_to_home_pose()

            self.sequence_finished = True
            self.get_logger().info('Smiley arrangement sequence finished')

        except Exception as exc:
            self.get_logger().error(f'Arrangement failed: {exc}')


def main(args=None):
    rclpy.init(args=args)

    node = BoxArranger()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()