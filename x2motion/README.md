# x2motion

（原名 x2ultra，2026-12-01 改名；Python 包和命令仍叫 `x2u`，ROS2 包和话题仍是 `x2u_*`、`/x2u/...`，环境变量仍是 `X2U_*`。）

AgiBot X2 Ultra 动作数据（术语见 [GLOSSARY.md](GLOSSARY.md)，决策见 [docs/adr](docs/adr)，接口见 [docs/contracts](docs/contracts)）。

- **离线线**：BONES-SEED → GMR → 片段 npz → 质检 → 带版本的训练集（supermimic 直接读）
- **实时线**：摄像头/视频 → MediaPipe 或 PEAR → GMR → 50 Hz 参考帧（ROS2 话题，可录制）

两条线共用 `src/x2u/retarget/configs/x2_task.json`（X2 任务定义）和 supermimic 的训练 MJCF（29 关节）。
同一个模型（`x2_ultra.xml`，sha256 记在 `config/paths.yaml`）也是 PolicyArena 的 `assets/agibot-x2-ultra`（由 supermimic 的
`scripts/export_arena_robot.py` 从训练场景导出）；`tests/test_core.py` 检查 supermimic 原件和 PolicyArena 包都没有漂移。

## 环境

| 环境 | 用途 | 创建 |
|---|---|---|
| `.venv` (py3.12) | 离线线、测试（可选，`.venv-live` 也能跑） | `UV_PROJECT_ENVIRONMENT=.venv uv sync --group dev --extra retarget` |
| `.venv-live` (py3.10) | 实时线（可与 ROS2 Humble 同用），也能跑离线线和测试 | `UV_PROJECT_ENVIRONMENT=.venv-live uv sync --python 3.10 --group dev --extra retarget --extra live` |

上一级的 `setup.sh` 只创建 `.venv-live`；只有它时一切照常，`.venv` 需要时再按上表单独创建。

命令行：`ln -s "$PWD/tools/x2u" ~/.local/bin/x2u`（在仓库根目录执行）之后任意目录直接 `x2u <模块> <命令>`，按模块自动选环境
（`video`/`camera` 用 `.venv-live`，其余优先用 `.venv`，没有 `.venv` 时退回 `.venv-live` 并在 stderr 提示一次；
`X2U_VENV=...` 可强制指定，相对仓库根目录或绝对路径）。`x2u`、`x2u <模块>`、`x2u <模块> <命令> -h` 逐级看帮助。常用场景与全部参数见 [docs/commands.md](docs/commands.md)。

| 模块 | 命令 |
|---|---|
| `offline` 离线数据重定向 | `ingest` `run` `report` `build-set` `export` |
| `video` 视频重定向 | `retarget <视频>` `render <视频>` |
| `camera` 摄像头实时 | `retarget` |
| `clip` 片段文件 | `view` `validate` |

资源（X2 模型、PEAR/MediaPipe 权重、BONES-SEED）在 `assets/`，说明与来源见 [assets/README.md](assets/README.md)。
路径配置在 `config/paths.yaml`（默认指向 `assets/`），本机覆盖写 `config/local.yaml`（不入库）或 `X2U_<KEY>` 环境变量。
现场标定单独放在 `calibration/`：`calibration/camera/`（相机标定 `camera.yaml`、内参 `intrinsics.yaml`、身高 `person_*.yaml`）和 `calibration/actor_zone/`（站位区 `actor_zone.yaml`、参数 `actor_tuning.yaml`），由 `x2u-calib` 写入；旧文件的备份 `*.yaml.bak-*` 不入库。

## 离线线

```bash
x2u offline ingest                     # 扫描 BONES-SEED -> manifests/sources/bones_seed.jsonl
x2u offline run --workers 8            # retarget -> convert -> qc，中间结果按 输入+配置+代码 的哈希缓存在 .cache/
x2u offline report -v                  # 质检汇总（阈值 config/qc.yaml，名单 manifests/lists/{allow,deny}.txt）
x2u offline build-set --name bones_gmr # -> output/sets/bones_gmr-vN/{packed,manifest.json}（只读）
```

缓存键：重定向 = 源文件 sha256 + X2 任务定义与适配器的哈希 + MJCF sha256 + 关节列表（随 `robot.welded_joints` 变）；
转换、质检 = 上一阶段的键 + `robot.foot_bodies`；每个阶段再加上它依赖的源码文件的哈希（清单见 `stages.py` 的 `STAGE_CODE`）
和一个手动版本号。改了代码或配置不用手动清缓存。源文件原地替换但没重新 `ingest` 时，`run` 发现大小或修改时间变了会重新计算哈希。

supermimic 训练：`--motion-file <仓库>/arena_show_handoff/x2motion/output/sets/bones_gmr-vN/packed`。

## 实时线

```bash
x2u camera retarget --perception mediapipe --preview
x2u video retarget clip.mp4 --perception pear --record      # 录成片段（跟踪中断超过 0.5 s 处切成多段）
x2u video retarget clip.mp4 --realtime --perception pear --ros2
x2u camera retarget --index 0 --perception pear --root-translation --preview --show-camera
```

生成源视频与重定向结果的并排视频（源视频 | 机器人，同一相机视角逐帧对齐；每个 `--perception` 方案一个机器人面板）：

```bash
x2u video render clip.mp4                        # -> output/videos/clip_source_mediapipe_pear.mp4
x2u video render clip.mp4 --perception pear      # 源视频 | PEAR 机器人
x2u video render clip.mp4 --root-translation --out /tmp/out.mp4 --panel-height 720
```

每个方案独立跑一遍实时管线（视频时间，不丢帧），面板标题显示该帧跟踪状态和全片接受率；给了两个方案时，结束时还会打印
两者的关节角差异（均值/p95、差异最大的关节）。默认 `--heading camera`（面向镜头 = 机器人面向观众）。

无显示器时可用 `MUJOCO_GL=egl` 做离屏渲染。如果系统已安装 Mesa EGL，但默认 EGL 驱动无法初始化，可在 Ubuntu 上指定软件 EGL：

```bash
MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  LIBGL_ALWAYS_SOFTWARE=1 x2u video render clip.mp4
```

`--root-translation` 让机器人跟随人的水平移动（默认原地，xy=0），`--camera-hfov-deg` 设相机水平视场角（默认 70°）。
`--preview` 是 MuJoCo 3D 视图：0.5 m 棋盘格地面、相机跟随骨盆、地面上画出最近 5 s 的根轨迹。语义见
[reference_frame 契约](docs/contracts/reference_frame.md)。

ROS2：先 `ros2/build.sh`（产物在 `~/.cache/x2u/ros2`，rosidl 不支持含中文的路径），然后在同一个 shell 里
`source /opt/ros/humble/setup.bash && source ~/.cache/x2u/ros2/install/setup.bash`，话题 `/x2u/reference_frame`。

## 代码来源

拷贝自 motion_redirect（ADR 0001）：GMR 求解器（`retarget/gmr`，MIT）、AgibotX2-Retargeter 的 NativeGMR/四肢重建/MediaPipe 构造/质检规则、
video2x2_runtime 的 PEAR ONNX 推理（`live/pear`，`pear_anim` 逐字节拷贝，勿改 `numpy_ops.py`）、supermimic 的后处理逻辑。
X2 任务定义的跟踪连杆与权重、BONES-SEED 的骨骼到连杆偏移按 soma-retargeter 的方法在训练模型上标定（ADR 0006）。
`tools/gen_retarget_configs.py` 生成任务定义与适配器，需要 AgibotX2-Retargeter 和 soma-retargeter 的本地副本（没有 `.venv` 时把
`.venv/bin/python` 换成 `.venv-live/bin/python`）：

```bash
.venv/bin/python tools/gen_retarget_configs.py \
  ~/桌面/motion_redirect/AgibotX2-Retargeter/gmr_x2_overlay/ik_configs ~/桌面/motion_redirect/soma-retargeter
```
