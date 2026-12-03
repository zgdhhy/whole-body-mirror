# WholeBodyMirror · 全身模仿

> 站在摄像头前，屏幕里的机器人同时抬手、转身、踢腿。

这是一个能完整跑起来的「全身动作镜像」系统：单目摄像头看到你，估计出 3D 人体姿态，重定向成 29 关节人形机器人 **AgiBot X2 Ultra** 的动作，再由一个神经网络策略在 MuJoCo 物理仿真里把它跟出来。浏览器里同时显示摄像头画面、半透明的参考鬼影和真实机器人——延迟大约两三百毫秒。

它不只是一个 demo：同一套代码还能离线批量重定向动捕数据、生成训练集、评估不同策略的跟踪质量，以及玩一个叫「墙来了」的体感小游戏。

![两个策略并排跟踪同一段动作，蓝色半透明是参考](PolicyArena/docs/side.png)

*同一个策略的两个检查点（橙、绿）跟踪同一段动作，蓝色半透明是它们各自要追的参考。这就是 PolicyArena 的日常。*

---

## 目录

- [一分钟看懂](#一分钟看懂)
- [它是怎么工作的](#它是怎么工作的)
- [仓库里有什么](#仓库里有什么)
- [十分钟跑起来](#十分钟跑起来)
- [第一次真正玩起来](#第一次真正玩起来)
- [命令速查](#命令速查)
- [两个子项目](#两个子项目)
- [现场标定与配置](#现场标定与配置)
- [大文件去哪了](#大文件去哪了)
- [踩过的坑](#踩过的坑)
- [想改代码，从哪读](#想改代码从哪读)
- [项目状态与已知限制](#项目状态与已知限制)
- [致谢](#致谢)

---

## 一分钟看懂

整套系统回答四个问题：

1. **看见人** —— 从一张普通 RGB 画面里估计出人体的 3D 姿态。
   `PEAR`（GPU，准，权重 2.9 GB）或 `MediaPipe`（CPU，轻，够用）。
2. **变成机器人能做的动作** —— 人的骨骼和机器人的关节对不上，用 `GMR` 做逆运动学，解出 X2 Ultra 的 29 个关节角，输出 **50 Hz 的参考帧**。
3. **让机器人跟住参考** —— 参考动作不等于机器人做得到。`SuperMimic`（默认）或 `MorphMimic` 策略根据当前状态和未来若干帧参考，输出关节目标，MuJoCo 负责物理。
4. **让演示稳定、好看** —— 脚锁、最小屈膝、重心平衡、对称推理、跟随走动……这些是参考整形，不需要重新训练。

如果你只想要一句话：

> **x2motion 负责「翻译」，PolicyArena 负责「演出」和「评分」。**

---

## 它是怎么工作的

```text
摄像头 / 视频
    │
    ▼
x2motion  (Python 3.10)
    MediaPipe 或 PEAR  →  人体 3D 姿态
    →  GMR 逆运动学
    →  50 Hz X2 Ultra 参考帧（29 关节）
    │
    ▼
PolicyArena  (Python 3.12)
    SuperMimic / MorphMimic 策略
    →  MuJoCo 里的 X2 Ultra
    →  浏览器：摄像头 + 3D 场景 + 策略诊断
```

两个项目通过一个**子进程 + 二进制 socket 协议**连接：PolicyArena 用 x2motion 的 Python 环境启动 `bridge.py`，参考帧走主 socket，JPEG 预览走独立 socket（拥塞时只丢旧图）。

这也是为什么两个目录**必须并排放**：

```text
whole-body-mirror/
├── PolicyArena/
└── x2motion/          ← 默认通过 ../x2motion/.venv-live/bin/python 启动
```

分开放也能跑，加 `--x2u-python /路径/x2motion/.venv-live/bin/python`，或设 `X2U_PYTHON`。

---

## 仓库里有什么

```text
whole-body-mirror/
├── README.md                  ← 你正在看的这篇
├── setup.sh                   一键建两个环境 + 校验资源
│
├── PolicyArena/               策略练武场 + 实时演示 + 小游戏
│   ├── README.md              完整文档（view / eval / replay / show / play）
│   ├── docs/commands.md       命令参考
│   ├── docs/side.png          上面那张对比图
│   ├── config/live.yaml       show / play 的现场默认配置
│   ├── src/policy_arena/
│   │   ├── core/              与策略无关的共享层（机器人、动作、场景、UI）
│   │   ├── replay/            只摆动作，不跑策略
│   │   ├── show/              实时演示（x2motion 子进程 + 参考整形）
│   │   └── play/              「墙来了」小游戏
│   ├── assets/                机器人包、策略、测试动作（大文件不进 git）
│   ├── play_holes/            空隙库（小 npz，随仓库分发）
│   └── tests/                 单元测试 + 前端测试
│
└── x2motion/                  X2 动作数据与重定向
    ├── README.md
    ├── GLOSSARY.md            术语表
    ├── docs/adr/              架构决策记录
    ├── docs/contracts/        参考帧、片段、训练集的接口契约
    ├── src/x2u/               源码（包名仍是 x2u）
    ├── assets/                PEAR / MediaPipe 权重、X2 模型（大文件不进 git）
    ├── calibration/           现场相机标定、站位区
    ├── output/                训练集、录制片段、渲染视频（不进 git）
    └── ros2/                  ROS2 消息、launch、相机节点
```

> **命名历史**：目录 2026-12-01 从 `x2ultra` 改名为 `x2motion`，但 Python 包、命令、ROS2 包、环境变量仍然是 `x2u` / `x2u_*` / `X2U_*`。搜代码时别只搜 `x2motion`。

---

## 十分钟跑起来

### 0. 前置条件

| 项 | 要求 |
|---|---|
| 系统 | Ubuntu 22.04（其他 Linux 大概率也行） |
| 显卡 | NVIDIA（源机器 RTX 3090）。**不需要系统 CUDA**，`onnxruntime-gpu` 自带 CUDA 12 / cuDNN 9 |
| Python | 系统 `/usr/bin/python3.10`；PolicyArena 用 3.12，uv 会自动下载 |
| 工具 | [`uv`](https://docs.astral.sh/uv/)：`curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| 摄像头 | 可选，没有就用视频或现成片段；`ls /dev/video*` 能查到即可 |
| 浏览器 | Chrome / Firefox（3D 场景需要 WebGL） |
| 磁盘 | 代码 + 资源约 4 GB，两个虚拟环境再约 4 GB |

### 1. 克隆

```bash
git clone git@github.com:zgdhhy/whole-body-mirror.git
cd whole-body-mirror
```

### 2. 补资源（关键一步）

**仓库里只有代码、配置和文档，没有模型权重、机器人网格和策略 onnx。** 这些文件被 `.gitignore` 排除，加起来约 3.76 GB，清单见[大文件去哪了](#大文件去哪了)。

把资源放回对应目录后再继续。没有资源时 `setup.sh` 不会报错，但 `arena show` 会在运行时报找不到模型——那不是代码坏了。

### 3. 建环境

```bash
bash setup.sh
```

它做四件事，任何一步也可以手动执行：

```bash
# 1) 校验 x2motion 资源（缺失的文件自动跳过）
(cd x2motion/assets && sha256sum -c --quiet --ignore-missing checksums.sha256)
# 2) PolicyArena 环境（Python 3.12）
(cd PolicyArena && uv sync --frozen --python 3.12)
# 3) x2motion 实时环境（Python 3.10 + MediaPipe + onnxruntime-gpu）
(cd x2motion && UV_PROJECT_ENVIRONMENT=.venv-live uv sync --frozen --python 3.10 \
   --group dev --extra retarget --extra live)
# 4) 自检：PEAR 必须能看到 CUDA
```

连不上 pypi.org 时加镜像：

```bash
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ bash setup.sh
```

最后一步应该打印类似：

```text
PEAR providers: [('CUDAExecutionProvider', {'use_tf32': 0}), 'CPUExecutionProvider']
```

### 4. 三条命令确认它还活着

```bash
cd PolicyArena

# a) 单元测试，约 20 秒
uv run pytest -q

# b) 不需要摄像头：用一段现成动作验证 子进程 → 策略 → 网页 整条链路
uv run arena show --trigger auto \
  --source replay:assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz
# 打开 http://localhost:8080，几秒后状态变成「实时跟踪」

# c) 真实摄像头 + CPU 感知（最简单的一次真人测试）
uv run arena show --source webcam:0 --perception mediapipe --trigger auto
```

---

## 第一次真正玩起来

### 实时模仿（show）

```bash
cd PolicyArena

# 默认：ROS2 相机、PEAR、站位触发、端口 8080
uv run arena show

# 直连摄像头，CPU 感知
uv run arena show --source webcam:0 --perception mediapipe --trigger auto

# 视频输入（按原帧率循环）
uv run arena show --source "video:$HOME/下载/dance.mp4" --trigger auto

# 换策略
uv run arena show --policy assets/agibot-x2-ultra-mm/policies/x2_all_A
```

页面分三栏：左栏是摄像头和输入设置，中间是 3D 场景（蓝色鬼影是重定向得到的参考），右栏是策略诊断。空格开始/暂停，`S` 开始或结束一轮，`C` 回中，`V` 回正视角，`M` 全屏。

默认一轮 60 秒（`config/live.yaml` 的 `round_s`），0 表示手动结束。人丢失超过 1 秒回站姿，跌倒后停 1 秒重新入场。

### 「墙来了」（play）

一堵墙从正前方迎面过来，墙上挖出一个人形空隙。你对着摄像头摆姿势，机器人跟着做，从空隙里穿过去。有三种结局：安稳过墙、擦墙（被推得踉跄）、撞碎（墙碎成几十块）。

```bash
uv run arena play
uv run arena play --source webcam:0 --perception mediapipe
```

还有「热身」（自由模仿）和「采集」（把机器人姿态做成新空隙）两个页面。

### 单独用 x2motion

```bash
# 摄像头实时重定向 + 3D 预览
x2u camera retarget --perception mediapipe --preview

# 视频重定向并录成片段
x2u video retarget clip.mp4 --perception pear --record

# 生成「源视频 | 机器人」并排视频
x2u video render clip.mp4
```

第一次用先建命令软链（在仓库根目录）：

```bash
ln -s "$PWD/x2motion/tools/x2u" ~/.local/bin/x2u
```

`x2u` 会按模块自动选环境；`X2U_VENV=...` 可强制指定。

---

## 命令速查

### PolicyArena（在 `PolicyArena/` 下运行）

| 命令 | 作用 | 需要策略 |
|---|---|---|
| `uv run arena show` | 实时演示：摄像头 → x2motion → 策略 → 仿真 | 是 |
| `uv run arena play` | 「墙来了」小游戏 | 是 |
| `uv run arena view --policy ... --motions ...` | 看策略跟踪动作，可多策略并排 | 是 |
| `uv run arena eval --policy ... --motions ...` | 批量评估，输出对比表 | 是 |
| `uv run arena info --policy ...` | 打印策略/机器人接口 | 是 |
| `uv run arena snapshot ...` | 离屏截图 | 是 |
| `uv run arena replay --motions ...` | 只摆参考动作，查超限位/穿地/自碰撞 | 否 |

`show` 的几个常用开关（完整列表见 `uv run arena show -h`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source` | `ros` | 也支持 `webcam:N`、`video:PATH`、`replay:NPZ` |
| `--perception` | `pear` | `pear`（GPU）或 `mediapipe`（CPU） |
| `--policy` | `x2_gencoord_13k` | 也可 `x2_gencoord_12k`、MorphMimic `x2_all_A` |
| `--trigger` | `zone` | `zone` 站位触发、`button` 页面按钮、`auto` 自动 |
| `--lookahead` | 11 帧 | 机器人等多少帧未来参考；0 = 策略完整窗口 |
| `--root-translation` | 关 | 跟随人的水平移动（单目深度噪声大，默认关） |
| `--host` / `--port` | `127.0.0.1` / `8080` | 局域网访问用 `--host 0.0.0.0` |

### x2motion

| 模块 | 命令 |
|---|---|
| `offline` | `ingest` `run` `report` `build-set` `export` |
| `video` | `retarget <视频>` `render <视频>` |
| `camera` | `retarget` |
| `clip` | `view` `validate` |

```bash
x2u offline ingest                  # 扫描 BONES-SEED
x2u offline run --workers 8         # 批量重定向
x2u offline report -v               # 质检汇总
x2u offline build-set --name bones_gmr   # 打包训练集
```

离线线需要额外建 `.venv`，并把 BONES-SEED 数据集放到 `x2motion/assets/datasets/bones_seed`。

---

## 两个子项目

### PolicyArena · 策略练武场

一个与策略无关的 MuJoCo 竞技场：把策略、机器人、参考动作放进同一个场景，观察、对比、评估。

- **策略**：直接给 SuperMimic 导出的 `.onnx`，接口由 `robot.yaml` 和模型输入维度自动推出；也支持 TorchScript 和 Python 插件。
- **机器人**：任意带浮动基座的 MJCF；`robot.yaml` 可选，能定义物理变体（质量、摩擦、增益）做鲁棒性测试。
- **参考动作**：npz / GMR pkl / Unitree csv，帧率自动重采样。
- **指标**：跟踪奖励、归一化回报、身体误差、跌倒时刻，`arena eval` 批量出表。

内置三个机器人包：`agibot-x2-ultra`（29 关节，含默认策略和 5 段测试动作）、`agibot-x2-ultra-mm`（MorphMimic 变体）、`unitree-g1`（`view` / `eval` 用）。

完整文档：[`PolicyArena/README.md`](PolicyArena/README.md) · 命令参考：[`PolicyArena/docs/commands.md`](PolicyArena/docs/commands.md)

### x2motion · X2 动作数据与重定向

两条线，共用同一套 X2 任务定义和训练 MJCF：

- **实时线**：摄像头/视频 → MediaPipe 或 PEAR → GMR → 50 Hz 参考帧，可发 ROS2、可录 npz。
- **离线线**：BONES-SEED → GMR → 片段 npz → 质检 → 带版本的训练集，Supermimic 直接读。

完整文档：[`x2motion/README.md`](x2motion/README.md) · 术语表：[`x2motion/GLOSSARY.md`](x2motion/GLOSSARY.md) · 命令：[`x2motion/docs/commands.md`](x2motion/docs/commands.md) · 接口契约：[`x2motion/docs/contracts/`](x2motion/docs/contracts/) · 决策记录：[`x2motion/docs/adr/`](x2motion/docs/adr/)

---

## 现场标定与配置

换相机或换机位时，需要重新标定，而不是改代码。

最省事的方式是在 show 页面顶栏点「站位标定」，它会按需拉起标定页。也可以单独运行：

```bash
# 在 x2motion 的实时环境里
x2motion/.venv-live/bin/x2u-calib --source webcam:0 --port 8091
# 打开 http://127.0.0.1:8091
```

标定结果写在：

| 文件 | 内容 |
|---|---|
| `x2motion/calibration/camera/camera.yaml` | 相机外参、尺度来源、地面高度 |
| `x2motion/calibration/camera/intrinsics.yaml` | 相机内参 |
| `x2motion/calibration/camera/person_default.yaml` | 身高档案（按本人身高做尺度） |
| `x2motion/calibration/actor_zone/actor_zone.yaml` | 站位区域 |

`show` 的默认参数在 `PolicyArena/config/live.yaml`，页面「控制面板 → 保存为默认」会写回这个文件；命令行参数只覆盖一次运行。配置项的定义和取值范围在 `src/policy_arena/show/livecfg.py`。

---

## 大文件去哪了

这是新人最容易卡住的地方：**clone 下来只有几 MB，跑不起来是正常的**。

| 路径 | 大小 | 用途 | 必需？ |
|---|---|---|---|
| `x2motion/assets/perception/pear/` | ~2.9 GB | PEAR 权重 | 用 PEAR 时必需 |
| `x2motion/assets/perception/mediapipe/pose_landmarker_lite.task` | 5.5 MB | MediaPipe 权重 | 用 MediaPipe 时必需 |
| `x2motion/assets/robot/x2_ultra/` | 86 MB | X2 模型 + 网格 | 实时线必需 |
| `PolicyArena/assets/agibot-x2-ultra/` | 143 MB | X2 策略、网格、测试动作 | `show` 必需 |
| `PolicyArena/assets/agibot-x2-ultra-mm/` | 148 MB | MorphMimic 策略、网格 | 用 MorphMimic 时必需 |
| `PolicyArena/assets/unitree-g1/` | 178 MB | G1 策略、动作 | `view` / `eval` 用 |
| `x2motion/assets/datasets/bones_seed/` | 986 MB | BONES-SEED 数据集 | 只有离线线需要 |
| `x2motion/output/` | 85 MB | 录制片段、训练集、渲染视频 | 可选 |

合计约 **3.76 GB**。`x2motion/assets/checksums.sha256` 覆盖 532 个文件，放好资源后可以校验：

```bash
cd x2motion/assets && sha256sum -c --quiet --ignore-missing checksums.sha256
```

**为什么不用 Git LFS？** GitHub 免费 LFS 只有 1 GB 存储/流量，光 PEAR 就 2.9 GB；Release 单文件上限 2 GB，也不够。

**建议的备份方式（三份）**：GitHub 存代码 · 移动硬盘/NAS 存完整资源包 · 云盘存同一份资源包 + sha256。资源一旦丢失，只能从原来的训练仓库重新导出，代码本身变不回来。

---

## 踩过的坑

- **`arena show` 启动后看不到人**：先确认资源齐全，再看左栏的感知状态。MediaPipe 对某些视频的开头完全检测不到人（比如舞蹈视频的前几秒），这是模型行为，换 PEAR 或换片段即可。
- **PEAR 报错找不到 CUDA**：先看 `setup.sh` 第 4 步打印的 providers。需要指定库目录时用 `PEAR_CUDA_LIB_DIR`；只想用 CPU 测试时加 `--allow-cpu`（约 388 ms/帧，很慢）。
- **摄像头选了 PEAR 但人位置乱跳**：背景里有镜子时，YOLOX 会把倒影当成人。演示背景尽量不要有镜子。
- **端口被占用**：`--port 8090`。按 Ctrl+C 会连同 x2motion 子进程一起退出。
- **SSH / 无显示器**：`show` 只用网页，不开 MuJoCo 窗口；设 `MUJOCO_GL=egl`，配合 `--host 0.0.0.0` 从别的机器访问。
- **`arena eval` 被杀**：X2 上开 6 个 worker 会 OOM，用 `--workers 2`。
- **想清缓存**：x2motion 的离线结果按「输入 + 配置 + 代码」哈希缓存在 `.cache/`，改了代码或配置会自动失效，不用手动删。
- **路径里有中文**：ROS2 的 rosidl 不支持，所以 `ros2/build.sh` 把产物放到 `~/.cache/x2u/ros2`。

---

## 想改代码，从哪读

| 我想…… | 先看 |
|---|---|
| 调 show 的参数 / 加一个控制项 | `PolicyArena/src/policy_arena/show/livecfg.py`、`config/live.yaml` |
| 改进重定向效果 | `x2motion/src/x2u/live/`、`x2motion/docs/contracts/reference_frame.md` |
| 改脚锁 / 平衡 / 参考整形 | `PolicyArena/src/policy_arena/show/`、`footlock.py` |
| 接一个新策略 | `PolicyArena/src/policy_arena/policy.py`、`PolicyArena/README.md` |
| 接一个新机器人 | `PolicyArena/README.md` 的「新机器人的配置」 |
| 生成训练集 | `x2motion/README.md` 的「离线线」、`docs/commands.md` |
| 玩小游戏 / 加关卡 | `PolicyArena/src/policy_arena/play/`、`play_holes/` |
| 排查 ROS2 双端 | `x2motion/ros2/` |

---

## 项目状态与已知限制

**2026-12 展会版**，主开发机 Ubuntu 22.04 + RTX 3090。实时链路约 30 fps，参考帧 50 Hz。`arena show` 默认 SuperMimic `x2_gencoord_13k` + PEAR + 站位触发。

已完成：评测框架、重力校准、图像脚接触、动力学修正/脚锁、策略与参数、区域保护（简化版）。「墙来了」、对称推理、跟随走动、双端模式、标定页都已落地。

已知限制：

- 只支持浮动基座机器人，地形只有平地。
- 单目深度噪声大：两脚前后、根节点平移不完全可靠，所以跟随走动默认关闭。
- PEAR 对镜子敏感；MediaPipe 对部分视频检测不到人。
- 策略本身有左右偏向，靠对称推理压住；换检查点要重新验证。
- 文档里的性能数字会随代码变化，**默认值以 `config/live.yaml` 和 `--help` 为准**。

---

## 致谢

这个项目站在很多开源工作上面：

- [MuJoCo](https://mujoco.org/) —— 物理仿真
- [GMR](https://github.com/YanjieZe/GMR)（MIT）—— 通用动作重定向 / 逆运动学
- [PEAR](https://github.com/ssunnypigg/PEAR) / `pear_anim` —— 单目 3D 人体姿态估计
- [MediaPipe](https://developers.google.com/mediapipe) —— 轻量姿态估计
- [Viser](https://github.com/nerfstudio-project/viser) —— 浏览器 3D
- SuperMimic / MorphMimic —— 跟踪策略与训练环境
- BONES-SEED —— 动捕数据集

x2motion 的部分代码拷贝自 `motion_redirect`（AgibotX2-Retargeter、video2x2_runtime、soma-retargeter），具体来源与许可证见 [`x2motion/README.md`](x2motion/README.md#代码来源) 和 [`x2motion/docs/adr/`](x2motion/docs/adr/)。

---

<sub>文档里的路径、命令和默认值都对应本仓库当前代码；如果对不上，以代码和 `--help` 为准。</sub>
