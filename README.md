# WholeBodyMirror

对着摄像头做动作，MuJoCo 里的 AgiBot X2 Ultra 跟着做。只要一个普通的 RGB 摄像头，从画面到机器人动起来大约三四百毫秒。

![实时演示](PolicyArena/docs/show.webp)

`arena show` 的页面：左边是摄像头画面和识别出的骨架，中间是机器人，右边是策略的诊断数据。这张图输入的是一段舞蹈视频，姿态估计用 MediaPipe，策略用 SuperMimic `x2_gencoord_13k`。

## 三个入口

### 实时演示 `arena show`

摄像头（或一段视频）里的人做什么，机器人就做什么。页面上可以随时换摄像头、换姿态估计模型、换策略，调延迟和平滑，打开相机标定。

```bash
cd PolicyArena
uv run arena show                                              # ROS2 相机、PEAR、打开 http://localhost:8080
uv run arena show --source webcam:0 --perception mediapipe      # 直连摄像头，CPU 姿态估计
uv run arena show --source "video:$HOME/下载/dance.mp4" --trigger auto
```

### 墙来了 `arena play`

一堵墙迎面推过来，墙上挖出一个机器人姿势的空隙。你摆出这个姿势，机器人跟着摆，从空隙里穿过去。按穿过的面积打分：90 分以上完美，80 分以上很好，75 分以上通过，再低墙就被撞碎。

![墙来了](PolicyArena/docs/play-game.webp)

同一页面还有「热身」（只跟着做动作）和「采集」（把你的姿势录下来，做成新的空隙）。

```bash
uv run arena play                                   # ROS2 相机、PEAR
uv run arena play --source webcam:0 --perception mediapipe
```

### 策略对比 `arena view`

几个策略跟踪同一段参考动作，并排放在同一个场景里。右侧实时显示每个策略的跟踪奖励、身体误差和关节负载，`arena eval` 可以对一批动作批量出表。

![两个策略并排跟踪](PolicyArena/docs/view-web.webp)

```bash
uv run arena view --ui web \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k \
            assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test
```

## 工作原理

```mermaid
flowchart LR
    A[摄像头 / 视频] --> B[x2motion]
    B --> B1[MediaPipe 或 PEAR<br/>人体 3D 姿态]
    B1 --> B2[GMR 逆运动学]
    B2 --> C[50 Hz 参考帧<br/>29 个关节角]
    C --> D[PolicyArena]
    D --> D1[参考整形<br/>脚锁 · 平滑 · 前瞻]
    D1 --> D2[SuperMimic 策略]
    D2 --> D3[MuJoCo 物理]
    D3 --> E[浏览器页面<br/>3D 场景 · 诊断]
```

- **x2motion** 负责把人的动作变成机器人的关节角。实时线处理摄像头和视频；离线线批量重定向动捕数据，生成训练集。
- **PolicyArena** 负责让机器人跟上参考帧，并把过程展示出来。它还提供策略对比、批量评估和动作检查。

PolicyArena 用 x2motion 的 Python 环境启动一个子进程（`show/bridge.py`），参考帧和摄像头预览图通过两个本地 socket 传回来。所以两个目录要并排放：

```text
whole-body-mirror/
├── PolicyArena/
└── x2motion/
```

分开放的话，用 `--x2u-python /路径/x2motion/.venv-live/bin/python` 或环境变量 `X2U_PYTHON` 指定解释器。

## 跑起来

### 环境

| 项目 | 要求 |
|---|---|
| 系统 | Ubuntu 22.04（其他 Linux 发行版未测试） |
| 显卡 | NVIDIA。不需要安装系统 CUDA，`onnxruntime-gpu` 自带 CUDA 12 和 cuDNN 9 |
| Python | x2motion 用 3.10，PolicyArena 用 3.12，都由 uv 管理 |
| 工具 | [uv](https://docs.astral.sh/uv/) |
| 浏览器 | Chrome 或 Firefox，需要 WebGL |
| 磁盘 | 资源约 3.4 GB，两个虚拟环境约 4 GB |

### 步骤

```bash
git clone git@github.com:zgdhhy/whole-body-mirror.git
cd whole-body-mirror
```

然后把资源放进对应的目录（见[大文件](#大文件)），再建环境：

```bash
bash setup.sh
```

`setup.sh` 会校验资源、创建两个虚拟环境，最后检查 PEAR 能否使用 CUDA。连不上 pypi.org 时加镜像：

```bash
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ bash setup.sh
```

装好后依次验证：

```bash
cd PolicyArena
uv run pytest -q                                    # 单元测试，约 20 秒

# 不用摄像头：拿一段现成的动作跑通 子进程 → 策略 → 网页
uv run arena show --trigger auto \
  --source replay:assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz

# 接上摄像头
uv run arena show --source webcam:0 --perception mediapipe --trigger auto
```

### 控制面板

演示时的参数不用改代码，都在 `show` 页面顶栏的控制面板里，按管线阶段分成五组，共 18 项。

![控制面板](PolicyArena/docs/show-config.webp)

最上面一行是摄像头、动捕、重定向、参考整形、策略五个阶段的实时状态。选中一项，右侧会说明它的作用，以及修改后是否需要重启 x2motion 子进程。「保存为默认」会把当前设置写进 `PolicyArena/config/live.yaml`，`show` 和 `play` 启动时都会读取它。

### 只用 x2motion

x2motion 可以脱离 PolicyArena 单独运行，把视频重定向成机器人的动作，也可以输出对比视频：

![同一段视频分别用 MediaPipe 和 PEAR 重定向](x2motion/docs/retarget-compare.webp)

```bash
x2u video render dance.mp4                     # 源视频 | 机器人，默认两个姿态估计各一个面板
x2u video retarget dance.mp4 --record          # 重定向并保存成片段
x2u camera retarget --perception mediapipe --preview
```

第一次使用先在仓库根目录建一个命令链接：`ln -s "$PWD/x2motion/tools/x2u" ~/.local/bin/x2u`。

## 现场标定

换相机或换机位后要重新标定，否则画面里的位置换算不成真实世界的位置。在 `show` 页面点顶栏的「站位标定」，或者单独启动标定页：

```bash
x2motion/.venv-live/bin/x2u-calib --source webcam:0 --port 8091
```

![站位标定](x2motion/docs/calibration.webp)

流程是拍照、在图上点选、保存三步。一共拍 25 张：先拍 5 张空场，再请人分别站到近左、近右、远左、远右、远处中间，每处站几秒。然后在图上点出画面的左右边线、地面上的四个角和原点。

| 文件 | 内容 |
|---|---|
| `x2motion/calibration/camera/camera.yaml` | 相机外参、尺度来源、地面高度 |
| `x2motion/calibration/camera/intrinsics.yaml` | 相机内参 |
| `x2motion/calibration/camera/person_default.yaml` | 身高档案，用来确定尺度 |
| `x2motion/calibration/actor_zone/actor_zone.yaml` | 站位区域 |

## 目录

```text
whole-body-mirror/
├── setup.sh
├── PolicyArena/
│   ├── src/policy_arena/
│   │   ├── core/          机器人、动作、场景、网页等与策略无关的部分
│   │   ├── replay/        动作回放与检查
│   │   ├── show/          实时演示
│   │   └── play/          墙来了
│   ├── assets/agibot-x2-ultra/   X2 Ultra 模型、两个策略、5 段测试动作
│   ├── play_holes/        空隙库，分简单、普通、困难三档
│   └── config/live.yaml   show 和 play 的默认参数
└── x2motion/
    ├── src/x2u/           包名是 x2u，命令和 ROS2 话题也都用这个名字
    │   ├── live/          实时重定向
    │   ├── retarget/      GMR 求解器和 X2 任务定义
    │   ├── offline/       离线线：扫描、重定向、质检、打包训练集
    │   └── calib/         站位标定页
    ├── assets/            姿态估计权重、X2 模型
    ├── calibration/       现场标定结果
    └── ros2/              ROS2 消息和 launch 文件
```

## 大文件

仓库里没有模型权重、机器人网格和策略文件，克隆后需要自己放进去。

| 路径 | 大小 | 用途 | 什么时候需要 |
|---|---|---|---|
| `PolicyArena/assets/agibot-x2-ultra/` | 143 MB | X2 Ultra 模型、策略、测试动作 | 运行 PolicyArena |
| `x2motion/assets/robot/x2_ultra/` | 86 MB | 重定向用的 X2 模型和网格 | 运行 x2motion |
| `x2motion/assets/perception/pear/` | 2.9 GB | PEAR 权重 | 用 PEAR 时 |
| `x2motion/assets/perception/mediapipe/` | 5.5 MB | MediaPipe 权重 | 用 MediaPipe 时 |
| `x2motion/assets/datasets/bones_seed/` | 986 MB | BONES-SEED 动捕数据 | 只有离线线需要 |

放好后可以校验：

```bash
cd x2motion/assets && sha256sum -c --quiet --ignore-missing checksums.sha256
```

## 常见问题

- **`arena show` 启动后一直检测不到人**：先确认资源齐全。MediaPipe 对有些视频的开头检测不到人，换成 PEAR 或换一段视频。
- **PEAR 报错找不到 CUDA**：看 `setup.sh` 最后打印的 providers。需要指定库目录时用环境变量 `PEAR_CUDA_LIB_DIR`；只想用 CPU 测试时加 `--allow-cpu`，大约 388 ms 一帧。
- **人的位置来回跳**：背景里有镜子时，PEAR 会把倒影当成另一个人。演示时避开镜子。
- **端口被占用**：加 `--port 8090`。
- **没有显示器，通过 SSH 运行**：设置 `MUJOCO_GL=egl`，加 `--host 0.0.0.0` 后从别的机器的浏览器访问。
- **`arena eval` 被系统杀掉**：同时开的评估进程太多，加 `--workers 2`。
- **路径里有中文**：ROS2 的代码生成工具不支持，所以 `ros2/build.sh` 把构建产物放在 `~/.cache/x2u/ros2`。

## 文档

| 文档 | 内容 |
|---|---|
| [PolicyArena/README.md](PolicyArena/README.md) | 策略诊断、评估、动作回放、实时演示、墙来了；机器人和策略的配置方法 |
| [PolicyArena/docs/commands.md](PolicyArena/docs/commands.md) | PolicyArena 的全部命令和参数 |
| [x2motion/README.md](x2motion/README.md) | 实时线、离线线、标定、ROS2 |
| [x2motion/docs/commands.md](x2motion/docs/commands.md) | x2motion 的全部命令和参数 |
| [x2motion/docs/contracts/](x2motion/docs/contracts/) | 参考帧、片段文件、训练集的格式约定 |
| [x2motion/docs/adr/](x2motion/docs/adr/) | 架构决策记录 |
| [x2motion/GLOSSARY.md](x2motion/GLOSSARY.md) | 术语表 |

## 致谢

- [MuJoCo](https://mujoco.org/)：物理仿真
- [GMR](https://github.com/YanjieZe/GMR)（MIT）：通用动作重定向
- [PEAR](https://github.com/ssunnypigg/PEAR) 和 MediaPipe：人体姿态估计
- [Viser](https://github.com/nerfstudio-project/viser)：浏览器里的 3D 场景
- SuperMimic：跟踪策略
- BONES-SEED：动捕数据集

x2motion 中部分代码来自 `motion_redirect`（AgibotX2-Retargeter、video2x2_runtime、soma-retargeter），来源和许可证见 [x2motion/README.md](x2motion/README.md#代码来源)。
