from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

# -----------------------------------------------------------------------------
# IMPORTANT
# -----------------------------------------------------------------------------
# 1) Change the import below to your *current* MyCobot lift env cfg class.
#    Example:
#    from .joint_pos_env_cfg import MyCobotCubeLiftEnvCfg
#
# 2) Make sure your local lift/mdp/__init__.py exports the custom reset function:
#       from .omnireset_events import *  # noqa: F401, F403
#
# 3) Copy mycobot_omnireset_events.py into the same task's mdp/ directory.
# -----------------------------------------------------------------------------

from .joint_pos_env_cfg import MyCobotCubeLiftEnvCfg  # <-- change if your class/file name is different
from ... import mdp


@configclass
class MyCobotCubeLiftOmniResetEnvCfg(MyCobotCubeLiftEnvCfg):
    """MyCobot lift task with OmniReset-style reset distribution.

    This keeps the normal IsaacLab lift reward/termination structure and changes only
    the reset-state distribution.
    """

    def __post_init__(self):
        super().__post_init__()

        # Replace the default object-only random reset with OmniReset.
        # NOTE:
        # - joint names below are examples for a common MyCobot 280-style chain.
        # - adapt them to the exact joint names in your USD.
        # - if your gripper is controlled by one master joint only, pass that one joint only.
        self.events.reset_object_position = EventTerm(
            func=mdp.omni_reset_mycobot_lift,
            mode="reset",
            params={
                # -----------------------------------------------------------------
                # Joint names
                # -----------------------------------------------------------------
                "arm_joint_names": [
                    "joint2_to_joint1",
                    "joint3_to_joint2",
                    "joint4_to_joint3",
                    "joint5_to_joint4",
                    "joint6_to_joint5",
                    "joint6output_to_joint6",
                ],
                # Example for 2 directly commanded gripper joints.
                # If you use a single controller joint + mimic joints, replace with ["<controller_joint_name>"]
                "gripper_joint_names": [
                    "gripper_controller",
                ],

                # -----------------------------------------------------------------
                # Reset probabilities
                # -----------------------------------------------------------------
                "p_reaching": 0.50,
                "p_near_object": 0.30,
                "p_grasped": 0.20,
                "p_near_goal": 0.00,

                # -----------------------------------------------------------------
                # Calibrated arm presets (EXAMPLE VALUES)
                # -----------------------------------------------------------------
                # These 3 presets are the important part. Replace them with poses you
                # already found in play/debug mode for your USD.
                #
                # Order must match arm_joint_names above.
                "near_object_arm_joint_pos": [0.10, -1.2, -0.25, 0.35, 0.19, 0.00],
                "grasped_arm_joint_pos": [0.102, -1.500, -0.238, 0.372, 0.205, -0.20],
                "near_goal_arm_joint_pos": [0.00, -0.72, -0.42, -0.08, 0.78, 0.00],

                # Optional: if omitted, reaching reset uses the robot default joint pose.
                # "reaching_arm_joint_pos": [0.0, -0.8, -0.3, 0.0, 0.7, 0.0],

                # -----------------------------------------------------------------
                # Gripper commands for reset (EXAMPLE VALUES)
                # -----------------------------------------------------------------
                # If gripper_joint_names has length 1, each list here must also have length 1.
                "gripper_open_pos": [0.15],
                "gripper_close_pos": [-0.4],

                # -----------------------------------------------------------------
                # Object placement
                # -----------------------------------------------------------------
                # Table start states for reaching / near-object resets.
                "table_object_x_range": (0.28, 0.34),
                "table_object_y_range": (-0.05, 0.05),
                "table_object_z": 0.04,
                "object_yaw_range": (-0.12, 0.12),

                # These two positions must be matched to the calibrated arm presets.
                # They are local coordinates inside one env (not including env origin).
                "grasped_object_pos_local": (0.31, 0.00, 0.00),
                "near_goal_object_pos_local": (0.31, 0.00, 0.18),

                # Small jitter so the policy does not memorize a single exact state.
                "grasped_object_xy_jitter": (0.004, 0.004),
                "near_goal_object_xy_jitter": (0.006, 0.006),
                "grasped_object_z_jitter": 0.003,
                "near_goal_object_z_jitter": 0.01,

                # Reset noise on robot joints
                "arm_joint_noise": 0.025,
                "gripper_joint_noise": 0.001,
            },
        )

        # Optional but recommended:
        # Because reset states are now more diverse, too much early goal-tracking pressure
        # can make the policy over-focus on the already-lifted states.
        # Start with the original rewards first. If training gets unstable, uncomment below.
        # self.rewards.object_goal_tracking.weight = 12.0
        # self.rewards.object_goal_tracking_fine_grained.weight = 3.0
