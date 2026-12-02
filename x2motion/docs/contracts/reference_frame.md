# 契约：参考帧（Reference Frame）

实时线以固定 **50 Hz** 发出参考帧；不加人为延迟，需要前瞻窗口的消费方自行缓冲。

每个 20 ms 节拍发出**最新一次** GMR 结果（感知约 20–30 Hz，因此相邻节拍可能重复同一姿态），
速度为同一朝向纪元内最近两次 GMR 结果的有限差分。节拍时刻 t 发出的是时间戳 ≤ t 的最新一帧的结果
（非实时视频回放按视频时间模拟时钟，同样遵守此规则，不会提前用到 t 之后的帧）。

- **重新归零后速度置 0**：重新归零朝向后，新朝向下的第一个姿态不与归零前的姿态做差分（否则会出现
  几十 m/s、rad/s 的假速度）；直到有两个归零后的姿态，速度才恢复为有限差分。
- **保持最后有效姿态**：人走出游戏区（M6，PolicyArena 桥的 `--zone feet`）或跟丢时，发出的姿态保持人在区内时最后一次
  被接受的姿态，`valid=false`，速度置 0；人回到区内后从新姿态继续。

录制时保留原始结果与相机时间戳，结束后重采样为 50 fps 片段。相邻两个被接受的结果间隔超过
0.5 s（`live/pipeline.py::RECORD_GAP_S`，如跟丢）时，在此处切开，每段各存一个片段（各自一个 npz、
一行清单，`clip_id` 后缀 `_s01`、`_s02`…；只有一段时无后缀），少于两个结果的段丢弃。不跨空档插值，
因此每个片段仍是均匀 50 fps、连续的普通片段，符合 `clip_npz.md`。

送入 GMR 前，人体关键点经过速度自适应低通（`--smoothing`，默认只对 PEAR 开启；MediaPipe 自带关键点平滑），
静止时截止 1 Hz、运动时最高 9 Hz，代价约 17 ms 滞后。

## 字段

与片段单帧同构（见 `clip_npz.md`），另加：

| 字段 | 类型 | 含义 |
|---|---|---|
| `stamp` | 时间 (ns) | 发出该帧的 50 Hz 节拍时刻（摄像头：墙钟；非实时视频回放：视频时间） |
| `seq` | uint64 | 单调递增序号，跳号表示丢帧 |
| `valid` | bool | false 表示跟丢（超过 0.5 s 没有被接受的感知结果）或人在游戏区外（M6）：姿态保持最后一次有效值，速度置 0，消费方应视为不可跟踪。首个有效姿态（人在区内）之前不发布任何帧 |
| `joint_names` | string[29] | 同片段 |
| `joint_pos`, `joint_vel` | float[29] | |
| `root_pos_w` | float[3] | xy：默认恒为 0；`--root-translation` 时为根节点平移（见下）。z 为 GMR 求得的 pelvis 高度 |
| `root_quat_w` | float[4] wxyz | 见坐标系 |
| `root_lin_vel_w`, `root_ang_vel_w` | float[3] | |
| `heading_epoch` | int | 该姿态所属的朝向纪元：其图像处理前重新归零的次数（Python 对象 `ReferenceFrame` 与 PolicyArena 桥的 FRAME 头携带；与姿态一起读出，换朝向的姿态不会带旧纪元） |

## 坐标系

- 重力对齐、z 向上。相机模型由 `--camera-calib` 决定：
  - `x2u camera retarget` 默认 `auto`：`calibration/camera/camera.yaml` 存在时用它（标定的 K、畸变与相机→世界
    旋转，忽略 `--camera-pitch-deg`、`--camera-hfov-deg`），不存在时退回下面的假定相机；
  - `x2u video retarget` / `video render` 默认 `off`：假定针孔相机，水平视场 `--camera-hfov-deg`（默认 70°），
    俯仰 `--camera-pitch-deg`（默认 0，即水平），无横滚（PolicyArena 桥另有 `--camera-roll-deg`）。
  - PolicyArena 桥（`show/bridge.py`）默认 `auto`，但 `video:` 源一律按 `off` 处理（视频不是现场相机拍的）。
  - 有标定时，K 按图像相对标定全幅的取景换算：整幅缩放（默认采集 1280x1024 再缩到 640 宽）焦距与主点同比例
    缩放；中心裁切（相机的小分辨率模式、驱动默认模式）焦距不变、主点平移；来源无法判断（驱动没给所请求的
    分辨率等）时拒绝运行并报错，不猜（`live/camera_calib.py::Framing`）。
- 朝向（`--heading start`，默认）：实时会话开始时把人的朝向归零，此后只表达朝向变化；可随时重新归零。
- 朝向（`--heading camera`）：人正对镜头即机器人朝 +x，适合人开头没有正对镜头的录制视频。
- 平移：默认不跟随（xy=0）。MediaPipe 与 PEAR 输出语义一致。

## 根节点平移（`--root-translation`）

xy = 人的骨盆自会话开始以来的水平位移，在朝向归零后的坐标系里表达（人朝前走 = 机器人沿 +x 走），
乘以 GMR 的根缩放（`adapters/*.json` 中 pelvis 的 `scale`，与离线线相同）。z 不变（不表达跳跃）。
重新归零朝向时平移原点一并归零。

- 来源：PEAR 用其透视相机头（ONNX 输出 `camera_raw`，解码见 `live/pear_pose.py::pear_root_camera`）；
  MediaPipe 用世界关键点与图像关键点之间的 PnP。
- 相机内参：有标定时来自 `camera.yaml`（见坐标系），否则 `--camera-hfov-deg`（默认 70°）。深度的米制尺度与
  焦距成正比，左右方向与焦距无关；要求绝对距离准确时应标定相机。PEAR 的骨架是零 beta 中性体（1.72 m），人的身高不同深度会按比例偏。
- 滤波：左右 τ=0.10 s，深度 τ=0.30 s（一阶低通）。单帧水平跳变超过 3 m/s + 0.15 m 视为离群并保持；
  持续 0.5 s 则从新位置继续（机器人不瞬移）。
- 实测（固定机位舞蹈视频，2026-11-18，PEAR 与 MediaPipe PnP 互相对照）：左右一致到约 2.4 cm RMS，
  深度约 15 cm RMS；原始深度抖动约 2 cm/帧。单目深度是弱轴。
- PEAR 选人：沿用与上一帧框重叠（IoU ≥ 0.3）的人，不再每次取最高分（镜子里的倒影曾在 1.9% 的帧上
  得分更高）；跟丢 10 次检测后才重新取最高分。此项对是否开启平移都生效。

## 传输

- 核心是纯 Python 对象 `x2u.live.ReferenceFrame`。
- ROS2：话题 `/x2u/reference_frame`，消息类型 `x2u_msgs/msg/ReferenceFrame`，QoS best-effort、depth 1。
- 录制：实时会话可存为普通片段 npz 并写入清单（人体源为 `mediapipe` 或 `pear`；有空档时按段存多个，见上）。
- 相机中断：PolicyArena 桥（`show/bridge.py`）里的实时相机源（webcam、ros）遇到相机空档（USB 重插、相机节点
  重启）不结束：源持续等待 / 重新打开，每 5 s 记一行日志；桥继续发 50 Hz 帧（0.5 s 后 `valid=false`、保持姿态）
  和每秒的 STATS 心跳（`camera: "waiting"`、`camera_wait_s`），画面恢复后自动继续。视频源仍在结尾结束。
