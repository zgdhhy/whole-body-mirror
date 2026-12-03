# x2motion

AgiBot X2 Ultra 的动作数据工具：把人的动作变成机器人 29 个关节的角度。

![同一段视频分别用 MediaPipe 和 PEAR 重定向](docs/retarget-compare.webp)

两条线，共用同一份 X2 任务定义（`src/x2u/retarget/configs/x2_task.json`）和 SuperMimic 训练用的机器人模型：

```mermaid
flowchart LR
    subgraph live[实时线]
        A[摄像头 / 视频] --> B[MediaPipe 或 PEAR] --> C[GMR 逆运动学] --> D[50 Hz 参考帧]
        D --> E[ROS2 话题]
        D --> F[片段 npz]
        D --> G[PolicyArena show]
    end
    subgraph offline[离线线]
        H[BONES-SEED 动捕数据] --> I[GMR] --> J[转换] --> K[质检] --> L[训练集]
    end
```

实时线处理摄像头和视频，输出 50 Hz 的参考帧。离线线批量处理动捕数据，筛出合格的片段，打包成带版本号的训练集。

目录名是 `x2motion`，Python 包、命令行工具、ROS2 包和环境变量仍然叫 `x2u`（`x2u.*`、`x2u-calib`、`/x2u/...`、`X2U_*`）。

## 环境

| 环境 | 用途 | 创建 |
|---|---|---|
| `.venv-live`（Python 3.10） | 实时线，可以和 ROS2 Humble 共用；也能跑离线线和测试 | `UV_PROJECT_ENVIRONMENT=.venv-live uv sync --python 3.10 --group dev --extra retarget --extra live` |
| `.venv`（Python 3.12） | 离线线和测试，可选 | `UV_PROJECT_ENVIRONMENT=.venv uv sync --group dev --extra retarget` |

上一级目录的 `setup.sh` 只创建 `.venv-live`。只有这一个环境时所有命令都能运行。

在仓库根目录执行 `ln -s "$PWD/tools/x2u" ~/.local/bin/x2u`，之后就可以在任何目录使用 `x2u` 命令。它会按模块选择环境：`video` 和 `camera` 用 `.venv-live`，其余优先用 `.venv`，没有时退回 `.venv-live`。`X2U_VENV` 可以强制指定。

| 模块 | 命令 |
|---|---|
| `offline` | `ingest` `run` `report` `build-set` `export` |
| `video` | `retarget <视频>` `render <视频>` |
| `camera` | `retarget` |
| `clip` | `view` `validate` |

`x2u <模块> <命令> -h` 查看参数。常用场景见 [docs/commands.md](docs/commands.md)。

## 实时线

```bash
x2u camera retarget --perception mediapipe --preview            # 摄像头，打开 MuJoCo 预览窗口
x2u video retarget dance.mp4 --perception pear --record         # 视频，保存成片段
x2u video retarget dance.mp4 --realtime --perception pear --ros2 # 按视频帧率发布 ROS2 话题
x2u video render dance.mp4                                      # 输出对比视频
```

姿态估计有两个选择：MediaPipe 在 CPU 上运行，PEAR 在 GPU 上运行，精度更高。

`x2u video render` 为每个姿态估计方案各生成一个机器人面板，和源视频并排输出到 `output/videos/`。面板标题显示当前的跟踪状态和整段的接受率。

![源视频与重定向结果](docs/retarget.webp)

```bash
x2u video render dance.mp4 --perception pear                    # 只用 PEAR
x2u video render dance.mp4 --root-translation --panel-height 720
```

`--preview` 打开的 MuJoCo 窗口里，相机跟随骨盆，地面上画出最近 5 秒的根节点轨迹。`--root-translation` 让机器人跟随人在画面里的水平移动，默认机器人留在原地。没有显示器时加 `MUJOCO_GL=egl` 做离屏渲染。

参考帧的坐标约定见 [docs/contracts/reference_frame.md](docs/contracts/reference_frame.md)。

### ROS2

```bash
ros2/build.sh
source /opt/ros/humble/setup.bash && source ~/.cache/x2u/ros2/install/setup.bash
```

构建产物放在 `~/.cache/x2u/ros2`，因为 ROS2 的代码生成工具不支持带中文的路径。参考帧发布在 `/x2u/reference_frame`。

## 离线线

```bash
x2u offline ingest                      # 扫描 BONES-SEED
x2u offline run --workers 8             # 重定向、转换、质检
x2u offline report -v                   # 质检汇总
x2u offline build-set --name bones_gmr  # 打包训练集
```

数据集默认放在 `assets/datasets/bones_seed`。每一步的清单写到 `manifests/`，由命令自动生成。

质检阈值在 `config/qc.yaml`。想强制保留某个片段，把它的 ID 写进 `manifests/lists/allow.txt`；强制剔除写进 `deny.txt`。

中间结果缓存在 `.cache/`，缓存键由源文件的哈希、任务定义、机器人模型和相关源码共同决定。修改了代码或配置之后，相关的缓存自动失效，不需要手动清理。

训练集输出到 `output/sets/<名字>-vN/`，每个版本只读。SuperMimic 训练时指定 `--motion-file <仓库>/x2motion/output/sets/bones_gmr-vN/packed`。

## 标定

现场标定把画面里的位置换算成真实世界的位置，换相机或换机位后需要重做。

```bash
x2u-calib serve --source webcam:0 --port 8091    # 打开 http://127.0.0.1:8091
```

![站位标定](docs/calibration.webp)

分三步：拍 25 张照片（5 张空场，再请人站到四个角和远处中间各拍几张），在图上点出画面的左右边线、地面上的四个角和原点，然后保存。详细步骤见 [docs/commands.md](docs/commands.md)。

| 文件 | 内容 |
|---|---|
| `calibration/camera/camera.yaml` | 相机外参、尺度来源、地面高度 |
| `calibration/camera/intrinsics.yaml` | 相机内参 |
| `calibration/camera/person_default.yaml` | 身高档案 |
| `calibration/actor_zone/actor_zone.yaml` | 站位区域 |
| `calibration/actor_zone/actor_tuning.yaml` | 站位检测的参数 |

`PolicyArena` 的 `show` 页面顶栏有「站位标定」按钮，可以直接打开这个页面。

## 资源与路径

机器人模型、姿态估计权重和数据集都在 `assets/` 下，获取方式见 [assets/README.md](assets/README.md)。放好之后可以校验：

```bash
cd assets && sha256sum -c --quiet --ignore-missing checksums.sha256
```

路径在 `config/paths.yaml` 里配置，默认指向 `assets/`。本机的路径写在 `config/local.yaml`（不提交），或者用环境变量 `X2U_<KEY>` 覆盖，例如 `X2U_OUTPUT_ROOT`、`X2U_DATASETS__BONES_SEED`。

| 位置 | 内容 |
|---|---|
| `config/` | 路径和质检阈值 |
| `calibration/` | 现场标定结果 |
| `manifests/` | 各步骤的清单，命令运行时生成 |
| `output/` | 训练集、录制的片段、渲染的视频 |
| `.cache/` | 中间结果，可以随时删除 |

## 目录

```text
x2motion/
├── src/x2u/
│   ├── live/         摄像头和视频的实时重定向：MediaPipe、PEAR、管线
│   ├── retarget/     GMR 求解器、X2 任务定义、各数据集的适配器
│   ├── offline/      离线线：扫描、重定向、质检、打包
│   ├── calib/        站位标定页
│   └── zone/         站位区的检测
├── ros2/             ROS2 的消息、节点和构建脚本
├── tools/            x2u 启动脚本、任务定义生成工具
└── docs/             命令参考、接口约定、架构决策
```

## 代码来源

部分代码复制自 `motion_redirect`：

- GMR 求解器（`retarget/gmr`，MIT）；
- AgibotX2-Retargeter 的 NativeGMR、四肢重建、MediaPipe 观测构造和质检规则；
- video2x2_runtime 的 PEAR ONNX 推理（`live/pear`，其中 `pear_anim` 是逐字节复制，不要修改 `numpy_ops.py`）；
- soma-retargeter 的骨骼到连杆偏移的标定方法。

详见 [docs/adr](docs/adr)。术语见 [GLOSSARY.md](GLOSSARY.md)。
