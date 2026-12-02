# 运行限位：soma 限位与训练模型取交集

实机是 X2 旗舰版（铭牌 "X2 Ultra"，厂商模型 v1.3.0，与训练模型一致），但训练模型的部分关节范围比实机宽：智元 RL 部署包 `lx2501_3_t2d5` 的 ankle_roll 为 ±15°，hip_yaw 收窄 10°，而旧数据约 11.6% 的帧超出这些范围。我们在 X2 任务定义中加入 `joint_limits`，取值来自 soma-retargeter 的 `agibot_x2ultra.urdf`，并与训练模型取交集作为运行限位。重定向（IK）、后处理裁剪、质检中的限位停留都以运行限位为准，因此片段一定同时落在实机与训练模型的范围内。训练 MJCF 本身不改（ADR 0004 仍成立，哈希不变）。比训练模型更宽的限位一律报错，不会被当成放宽；soma 的 waist_pitch ±28° 来自 v1.4.0（旗舰焕新版），因此不采用，仍为 ±18°。

## Considered Options

- **部署包限位**：与真机固件最接近，但在 waist_yaw、手腕处比训练模型更宽，取交集后与 soma 方案只差约 0.5°（shoulder_roll）；用户选定 soma。
- **直接修改训练 MJCF 的限位**：需要与 supermimic 同步改动并重建全部数据，暂不做；如果以后训练侧也要收窄，把这份 `joint_limits` 搬进 MJCF 即可。

## Consequences

- 训练模型与运行限位之间允许存在差：supermimic 训练时的关节范围仍是 MJCF 中的值，策略可能探索到运行限位之外，这需要训练侧自行约束。
- 片段契约中 `joint_pos` 的范围是运行限位，而不是 MJCF 限位。
