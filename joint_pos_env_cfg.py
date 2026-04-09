# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.managers import CurriculumTermCfg as CurrTerm

from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from .mycobot import MYCOBOT_280_ADAPTIVE_GRIPPER_CFG  # isort: skip


from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, ContactSensorCfg
from ..mycobot2 import mycobot_reward


@configclass
class MyCobotCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # -------------------------------------------------
        # robot
        # -------------------------------------------------
        self.scene.robot = MYCOBOT_280_ADAPTIVE_GRIPPER_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )

        # -------------------------------------------------
        # actions
        # -------------------------------------------------
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "joint2_to_joint1",
                "joint3_to_joint2",
                "joint4_to_joint3",
                "joint5_to_joint4",
                "joint6_to_joint5",
                "joint6output_to_joint6",
            ],
            scale=0.2,
            use_default_offset=True,
        )

        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "gripper_controller",
            ],
            open_command_expr={
                "gripper_controller": 0.15 ,
            },
            close_command_expr={
                "gripper_controller": -0.4,
            },
        )

        # -------------------------------------------------
        # task workspace for myCobot 280
        # -------------------------------------------------
        self.scene.table.init_state.pos = (0.24, 0.0, 0.0)

        # object spawn: mycobot reach에 맞게 안쪽으로 배치
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.20, 0.0, 0.04],
                rot=[1, 0, 0, 0],
            ),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.4, 0.4, 0.4),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )
        

        # lifted object goal command range
        self.commands.object_pose.body_name = "joint6_flange"
        self.commands.object_pose.ranges.pos_x = (0.16, 0.24)
        self.commands.object_pose.ranges.pos_y = (-0.08, 0.08)
        self.commands.object_pose.ranges.pos_z = (0.12, 0.20)

        self.commands.object_pose.debug_vis = False

        # -------------------------------------------------
        # end-effector frame
        # -------------------------------------------------
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/firefighter/joint1",
            debug_vis=True,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/firefighter/joint6_flange",
                    name="end_effector",
                    # gripper 중심점까지의 1차 추정치
                    # 실제 grasp center가 다르면 여기만 수정하면 됨
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.115],
                    ),
                ),
            ],
        )
        self.rewards.reaching_object.weight=3.0
        self.rewards.lifting_object.weight=50.0




@configclass
class MyCobotCubeLiftEnvCfg_PLAY(MyCobotCubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

        self.events.reset_object_position = EventTerm(
            func=mdp.omni_reset_mycobot_lift,
            mode="reset",
            params={
                "arm_joint_names": [
                    "joint2_to_joint1",
                    "joint3_to_joint2",
                    "joint4_to_joint3",
                    "joint5_to_joint4",
                    "joint6_to_joint5",
                    "joint6output_to_joint6",
                ],
                "gripper_joint_names": ["gripper_controller"],

                "p_reaching": 0.40,
                "p_near_object": 0.30,
                "p_grasped": 0.20,
                "p_near_goal": 0.10,

                "near_object_arm_joint_pos": [0.00, -0.95, -0.55, -0.10, 0.85, 0.00],
                "grasped_arm_joint_pos": [0.102, -1.500, -0.238, 0.372, 0.205, -0.20],
                "near_goal_arm_joint_pos": [0.00, -0.72, -0.42, -0.08, 0.78, 0.00],

                "gripper_open_pos": [0.15],
                "gripper_close_pos": [-0.4],

                "table_object_x_range": (0.18, 0.24),
                "table_object_y_range": (-0.05, 0.05),
                "table_object_z": 0.04,

                "grasped_object_pos_local": (0.31, 0.01, 0.00),
                "near_goal_object_pos_local": (0.31, 0.00, 0.18),

                "forced_mode_per_env": [2],
                "arm_joint_noise": 0.0,
                "gripper_joint_noise": 0.0,
                "grasped_object_xy_jitter": (0.0, 0.0),
                "near_goal_object_xy_jitter": (0.0, 0.0),
                "grasped_object_z_jitter": 0.0,
                "near_goal_object_z_jitter": 0.0,
                "object_yaw_range": (0.0, 0.0),
            },
        )