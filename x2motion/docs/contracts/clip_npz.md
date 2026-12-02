# 契约：片段 npz（Clip）

片段是一个 `.npz`，与 supermimic / mjlab `MotionLoader`
（`supermimic_ws/mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py`）直接兼容。
`x2u.core.motion.validate_clip` 是本契约的可执行版本。

| 键 | 形状 | dtype | 含义 |
|---|---|---|---|
| `fps` | (1,) | float32 | 帧率，固定 50 |
| `joint_names` | (29,) | str | 必须与 X2 Ultra 关节顺序逐项相同（见下） |
| `joint_pos` | (T, 29) | float32 | 关节角，rad，已裁到运行限位内（训练模型限位按实机收窄，见 ADR 0005） |
| `joint_vel` | (T, 29) | float32 | 关节角速度，rad/s，中心差分 |
| `root_pos_w` | (T, 3) | float32 | pelvis（自由关节）世界位置，m，z 向上；最低脚接触点贴地 z=0 |
| `root_quat_w` | (T, 4) | float32 | pelvis 世界朝向，**wxyz**，单位四元数，w ≥ 0 |
| `root_lin_vel_w` | (T, 3) | float32 | 世界系线速度，m/s |
| `root_ang_vel_w` | (T, 3) | float32 | 世界系角速度，rad/s |

## 关节顺序（29）

训练 MJCF 的关节顺序去掉 `head_yaw_joint`、`head_pitch_joint`：

```
left_hip_pitch  left_hip_roll  left_hip_yaw  left_knee  left_ankle_pitch  left_ankle_roll
right_hip_pitch right_hip_roll right_hip_yaw right_knee right_ankle_pitch right_ankle_roll
waist_yaw waist_pitch waist_roll
left_shoulder_pitch  left_shoulder_roll  left_shoulder_yaw  left_elbow  left_wrist_yaw  left_wrist_pitch  left_wrist_roll
right_shoulder_pitch right_shoulder_roll right_shoulder_yaw right_elbow right_wrist_yaw right_wrist_pitch right_wrist_roll
```
（实际名称均带 `_joint` 后缀。）由 `x2u.core.robot` 从模型推导，不手写。

## 来源记录

片段的人体源、后端、配置哈希、质检结果记在清单里，不写进 npz（`MotionLoader` 只读上表字段）。
