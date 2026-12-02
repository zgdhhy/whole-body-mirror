# 契约：训练集（Training Set）

训练集位于 `<output_root>/sets/<name>-v<N>/`（默认 `output/sets/`），发布后不可修改；改动只能发布新版本号。

```
<name>-vN/
  packed/                 # MotionLoader 的 packed 目录格式（与 mjlab scripts/pack_motions.py 相同）
    joint_names.json
    motion_ends.npy       # 每个片段结束位置的累计帧数 (int64)
    motion_names.json     # 片段 id，按打包顺序
    joint_pos.npy  joint_vel.npy  root_pos_w.npy  root_quat_w.npy  root_lin_vel_w.npy  root_ang_vel_w.npy
  manifest.json           # 训练集清单：版本、创建时间、机器人模型哈希、X2 任务定义哈希、
                          # 质检阈值、名单、每个片段的来源与质检结果
```

supermimic 使用方式：训练命令的 motion file 指向 `<name>-vN/packed`。packed 格式不存 fps，固定为 50。
