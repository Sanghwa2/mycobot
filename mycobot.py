# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# 반드시 실제 절대경로로 바꾸세요.
MYCOBOT_280_ADAPTIVE_GRIPPER_USD = (
    "/home/image/mycobot/adaptive2.usd"
)

MYCOBOT_280_ADAPTIVE_GRIPPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=MYCOBOT_280_ADAPTIVE_GRIPPER_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            disable_gravity=False,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "joint2_to_joint1": 0.0,
            "joint3_to_joint2": 0.0,
            "joint4_to_joint3": 0.0,
            "joint5_to_joint4": -1.3,
            "joint6_to_joint5": 0.0,
            "joint6output_to_joint6": 0.0,
            "gripper_controller": 0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint2_to_joint1",
                "joint3_to_joint2",
                "joint4_to_joint3",
                "joint5_to_joint4",
                "joint6_to_joint5",
                "joint6output_to_joint6",
            ],
            effort_limit_sim=80.0,
            velocity_limit_sim=2.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[
                "gripper_controller",
            ],
            effort_limit_sim=20.0,
            velocity_limit_sim=1.0,
            stiffness=2e3,
            damping=1e2,
        ),
    },
)