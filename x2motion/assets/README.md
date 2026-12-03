# x2motion/assets

模型权重、机器人模型和数据集放在这里。它们体积太大，默认**不进 git**：`.gitignore` 只放行本文件和 `checksums.sha256`。

## 目录

| 路径 | 大小 | 内容 | 什么时候需要 |
|---|---|---|---|
| `perception/pear/` | ~2.9 GB | PEAR 权重（`models/onnx/`） | 用 `--perception pear` 时 |
| `perception/mediapipe/pose_landmarker_lite.task` | 5.5 MB | MediaPipe 姿态模型 | 用 `--perception mediapipe` 时 |
| `robot/x2_ultra/` | 86 MB | `x2_ultra.xml` + 网格（29 关节，头部两关节焊死） | 实时线和离线线都需要 |
| `datasets/bones_seed/` | 986 MB | BONES-SEED 动捕数据（bvh） | 只有离线线需要 |

PEAR 的目录结构：

```text
perception/pear/
└── models/onnx/
    ├── yolox_x_640_bs1.onnx
    ├── pear_parameter_network_bs1.onnx
    └── pear_parameter_network_bs1.onnx.data
```

`robot/x2_ultra/x2_ultra.xml` 的 sha256 记录在 [`../config/paths.yaml`](../config/paths.yaml)；它和 supermimic 的训练 MJCF、PolicyArena 的 `assets/agibot-x2-ultra/` 是同一个模型，测试会在这些原件存在时检查没有漂移。

## 校验

```bash
cd x2motion/assets
sha256sum -c --quiet --ignore-missing checksums.sha256
```

`--ignore-missing` 允许只放了一部分资源（例如只跑实时线，没有 BONES-SEED）。缺文件时不会报错，但对应的功能会在运行时提示找不到模型。

## 从哪来

- **交接包**：`arena_show_handoff.tar.gz` 里带全套资源，解包后拷进对应目录即可。
- **重新导出**：PEAR 权重来自 PEAR 官方发布；`x2_ultra` 由 supermimic 的 `scripts/export_arena_robot.py` 从训练场景导出（做法见 PolicyArena README 的「AgiBot X2 Ultra」）；BONES-SEED 来自数据集官方发布。

这些文件无法从代码重新生成，备份时请和代码一起保存三份。
