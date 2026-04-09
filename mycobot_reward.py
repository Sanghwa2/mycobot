
from __future__ import annotations
import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.sensors import ContactSensor


def object_between_fingers_optimized(
    env,
    xy_std: float,
    z_std: float,
    symmetry_std: float,
    target_gap: float,
    min_gap: float,
    max_gap: float,
    gap_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    left_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_finger_frame"),
    right_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_finger_frame"),
) -> torch.Tensor:
    object_asset: RigidObject = env.scene[object_cfg.name]
    left_frame: FrameTransformer = env.scene[left_frame_cfg.name]
    right_frame: FrameTransformer = env.scene[right_frame_cfg.name]

    obj_pos = object_asset.data.root_pos_w                      # (N, 3)
    left_pos = left_frame.data.target_pos_w[..., 0, :]         # (N, 3)
    right_pos = right_frame.data.target_pos_w[..., 0, :]       # (N, 3)

    mid_pos = 0.5 * (left_pos + right_pos)
    gap = torch.norm(left_pos - right_pos, dim=1)

    # 1) 손가락 중점과 물체 중심의 XY 정렬
    obj_xy = obj_pos[:, :2]
    mid_xy = mid_pos[:, :2]
    xy_dist = torch.norm(obj_xy - mid_xy, dim=1)
    xy_reward = torch.exp(-(xy_dist ** 2) / (2.0 * xy_std ** 2))

    # 2) 손가락 중점 높이와 물체 중심 높이 정렬
    z_dist = torch.abs(obj_pos[:, 2] - mid_pos[:, 2])
    z_reward = torch.exp(-(z_dist ** 2) / (2.0 * z_std ** 2))

    # 3) 좌우 손가락까지의 거리 대칭성
    left_dist = torch.norm(obj_pos - left_pos, dim=1)
    right_dist = torch.norm(obj_pos - right_pos, dim=1)
    symmetry_reward = torch.exp(-((left_dist - right_dist) ** 2) / (2.0 * symmetry_std ** 2))

    # 4) gap이 너무 좁으면 보상 차단
    open_gate = torch.sigmoid((gap - min_gap) / gap_std)

    # 5) gap이 너무 넓어도 안 좋으므로 target_gap 근처 선호
    gap_center_reward = torch.exp(-((gap - target_gap) ** 2) / (2.0 * gap_std ** 2))

    # 6) max_gap보다 너무 벌어지면 억제
    max_gate = torch.sigmoid((max_gap - gap) / gap_std)

    return xy_reward * z_reward * symmetry_reward * open_gate * gap_center_reward * max_gate

def premature_close_penalty(
    env,
    min_gap: float,
    table_height: float,
    lift_height: float,
    left_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_finger_frame"),
    right_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_finger_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    left_frame: FrameTransformer = env.scene[left_frame_cfg.name]
    right_frame: FrameTransformer = env.scene[right_frame_cfg.name]
    object_asset: RigidObject = env.scene[object_cfg.name]

    left_pos = left_frame.data.target_pos_w[..., 0, :]
    right_pos = right_frame.data.target_pos_w[..., 0, :]
    gap = torch.norm(left_pos - right_pos, dim=1)

    obj_z = object_asset.data.root_pos_w[:, 2]

    closed = (gap < min_gap).float()
    not_lifted = (obj_z < table_height + lift_height).float()

    return -(closed * not_lifted)


def table_contact_force_penalty(
    env,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # filtered contact force history: (N, T, B, M, 3)
    forces = sensor.data.force_matrix_w_history

    # filtering 실패/미설정 시 안전하게 0 반환
    if forces is None:
        return torch.zeros(env.num_envs, device=env.device)

    # 접촉력 크기
    force_norm = torch.norm(forces, dim=-1)

    # 최근 history에서 가장 큰 값 사용
    max_force = force_norm.amax(dim=(1, 2, 3))

    # threshold 초과분만 패널티
    return torch.clamp(max_force - threshold, min=0.0)

def arm_action_rate_l2(env, arm_dim: int = 6) -> torch.Tensor:
    delta = env.action_manager.action[:, :arm_dim] - env.action_manager.prev_action[:, :arm_dim]
    return torch.sum(torch.square(delta), dim=1)

def vertical_approach_reward(
    env,
    near_dist: float,
    dist_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the EE for pointing downward when close to the cube."""

    object_asset: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    obj_pos = object_asset.data.root_pos_w                         # (N, 3)
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]                # (N, 3)
    ee_quat = ee_frame.data.target_quat_w[..., 0, :]              # (N, 4)

    # EE가 큐브에 얼마나 가까운지
    ee_obj_dist = torch.norm(obj_pos - ee_pos, dim=1)

    # 가까울수록 orientation reward를 강하게 켜는 gate
    near_gate = torch.sigmoid((near_dist - ee_obj_dist) / dist_std)

    # quaternion -> rotation matrix의 z축 추출
    qw, qx, qy, qz = ee_quat[:, 0], ee_quat[:, 1], ee_quat[:, 2], ee_quat[:, 3]

    # rotation matrix 3rd column = local z-axis in world
    z_axis = torch.stack(
        [
            2 * (qx * qz + qw * qy),
            2 * (qy * qz - qw * qx),
            1 - 2 * (qx * qx + qy * qy),
        ],
        dim=1,
    )

    world_down = torch.tensor([0.0, 0.0, -1.0], device=z_axis.device).unsqueeze(0)

    # 1이면 완전히 아래, -1이면 위
    align = torch.sum(z_axis * world_down, dim=1)

    # [0,1] 범위 보상
    orient_reward = 0.5 * (align + 1.0)

    return near_gate * orient_reward

def finger_below_height_penalty(
    env,
    min_height: float,
    left_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_finger_frame"),
    right_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_finger_frame"),
) -> torch.Tensor:
    """Penalty when either fingertip goes below a minimum world z height."""
    left_frame: FrameTransformer = env.scene[left_frame_cfg.name]
    right_frame: FrameTransformer = env.scene[right_frame_cfg.name]

    left_z = left_frame.data.target_pos_w[..., 0, 2]
    right_z = right_frame.data.target_pos_w[..., 0, 2]
    min_finger_z = torch.minimum(left_z, right_z)

    # below -> positive penalty magnitude
    return torch.clamp(min_height - min_finger_z, min=0.0)


def finger_below_object_penalty(
    env,
    margin: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    left_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_finger_frame"),
    right_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_finger_frame"),
) -> torch.Tensor:
    """Penalty when fingertips go below the object center height minus a margin."""
    obj = env.scene[object_cfg.name]
    left_frame: FrameTransformer = env.scene[left_frame_cfg.name]
    right_frame: FrameTransformer = env.scene[right_frame_cfg.name]

    obj_z = obj.data.root_pos_w[:, 2]
    left_z = left_frame.data.target_pos_w[..., 0, 2]
    right_z = right_frame.data.target_pos_w[..., 0, 2]
    min_finger_z = torch.minimum(left_z, right_z)

    target_min_z = obj_z - margin
    return torch.clamp(target_min_z - min_finger_z, min=0.0)