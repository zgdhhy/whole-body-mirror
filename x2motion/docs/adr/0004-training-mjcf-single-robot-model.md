# supermimic 训练用 MJCF 是唯一机器人模型

所有阶段（重定向、后处理、质检、实时）都使用 supermimic 训练所用的 `x2_ultra.xml`（URDF v1.3.0），并与训练侧一样焊死两个头部关节，得到 29 关节。此前 GMR 实时脚本用 v1.3.0 场景（31 关节）、soma 用 v1.4.0（X2 Ultra-N），关节范围不同，训练前还要再裁剪。模型（木兰宽松许可证 v2）逐字节复制到 `assets/robot/x2_ultra/`，并校验内容哈希；supermimic 一侧的模型若变化，测试会报漂移，必须显式重新复制并更新哈希，避免训练与数据悄然错位。

补充（2026-11-18）：PolicyArena 的 `assets/agibot-x2-ultra` 由 supermimic `src/supermimic/scripts/export_arena_robot.py` 从 mjlab 训练场景导出（带训练的执行器与仿真参数，导出时逐字段校验），`robot.yaml` 的 `source.sha256` 记录源模型哈希。x2motion 与 PolicyArena 的测试都会比对这个哈希和网格，模型改变时三处需一起更新：重新复制到 `assets/robot/`、更新 `robot.sha256`、重新导出 PolicyArena 包。
