# arena 命令参考

命令格式统一为：

```bash
uv run arena <命令> [参数]
```

在 `PolicyArena/` 目录下运行。`uv run` 会自动使用本项目的 `.venv`（环境怎么创建见 [README](../README.md#安装)，或交接包根目录的 `setup.sh`）。

| 命令 | 作用 | 需要策略 | 前端 |
|---|---|---|---|
| `view` | 看一个或多个策略跟踪参考动作，并排比较 | 是 | 原生 MuJoCo 窗口 / 网页 |
| `eval` | 每个策略跑每段动作，输出对比表 | 是 | 终端（可写 CSV） |
| `info` | 打印策略和机器人的接口：观测布局、关节、执行器 | 是 | 终端 |
| `snapshot` | 离屏渲染几张截图 | 是 | 无（写 PNG） |
| `replay` | 把参考动作原样摆到机器人上，逐帧检查超限位、穿地、自碰撞 | 否 | 原生 MuJoCo 窗口 / 网页 |
| `show` | 实时演示：摄像头 / 视频 → x2motion 实时重定向 → 策略驱动仿真 X2 | 是 | 网页 |
| `play` | 墙来了小游戏：热身 · 游玩 · 采集 | 是 | 网页 |

**查看帮助**：`uv run arena -h` 列出全部命令，`uv run arena show -h` 列出某个命令的全部参数。

**另一种写法**：`replay`、`show`、`play` 也可以作为模块运行，例如 `uv run python -m policy_arena.play ...`，参数相同。

**参数写法**（由 tyro 生成）：

- 参数名里的下划线写成连字符，例如 `--root-translation`、`--lost-stand-s`。
- 布尔参数成对出现：`--foot-lock` 打开，`--no-foot-lock` 关闭。
- 列表参数在一个参数名后面连续写多个值：`--policy A.onnx B.onnx`、`--at 2 5`。

**路径**：命令行里的相对路径以当前目录为基准，`~` 会展开。不加参数时的默认路径（默认策略、`play_holes/`、`recordings/`、`config/live.yaml`）都按 `PolicyArena/` 解析，与当前目录无关。

**策略写法**：`--policy` 可以是模型文件（`.onnx` / TorchScript `.pt`）、策略 yaml，或包含 `policy.yaml` 的目录。可以加上机器人和变体：

| 写法 | 含义 |
|---|---|
| `策略路径` | 机器人用策略上级目录里的 `robot.yaml` |
| `策略路径@机器人路径` | 在另一个机器人上运行这个策略 |
| `策略路径@机器人路径:变体` | 另一个机器人的物理变体 |
| `策略路径@:变体` | 原机器人的物理变体（如 `@:heavy`） |

---

## 一、常用场景

### 1. 看一个策略跟踪动作

```bash
uv run arena view \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test                       # 有显示器时打开原生窗口

uv run arena view --ui web \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test                       # 网页诊断，打开 http://localhost:8080
```

`--ui auto`（默认）在有 `DISPLAY` / `WAYLAND_DISPLAY` 时用原生窗口，否则用网页。原生窗口按键见 [README](../README.md#原生窗口按键)。

### 2. 并排比较几个策略

```bash
uv run arena view \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test

uv run arena view --layout overlay ...                                # 重叠在同一位置，而不是横向排开
uv run arena view --policy "assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx@:heavy" \
  --motions assets/unitree-g1/motions/test                            # 同一个策略换到更重的机器人变体上
```

### 3. 批量评估，输出对比表

```bash
uv run arena eval \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test --workers 2 --reset-on-fall --out cmp.csv
uv run arena eval --policy ... --motions DIR --limit 20               # 只跑前 20 段
uv run arena eval --policy ... --motions DIR --clips walk_001 run_003 # 只跑指定片段
```

终端里打印每个策略的归一化回报（平均和按帧数加权）、跌倒次数、身体位置误差；`--out` 写出每段动作、每个策略一行的 CSV。

### 4. 检查策略接口对不对

```bash
uv run arena info --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k
uv run arena info --robot assets/agibot-x2-ultra
uv run arena info --policy path/to/model.onnx --motions assets/agibot-x2-ultra/motions/test
```

加了 `--motions` 会在第一段动作上真正拼出观测，逐组对比模型的输入维度，并打印第一步动作的大小。新接入策略时先跑这个。

### 5. 离屏截图

```bash
uv run arena snapshot --policy ... --motions ... --at 2 5 --out shot.png   # → shot_t2.png、shot_t5.png
MUJOCO_GL=egl uv run arena snapshot ...                                     # 没有显示器的机器
```

### 6. 只看动作，不跑策略

```bash
uv run arena replay --motions assets/agibot-x2-ultra/motions/test           # 自动找到上级目录的 robot.yaml
uv run arena replay --motions ../x2motion/output/live_sessions --robot assets/agibot-x2-ultra   # 看 x2motion 录下的片段
uv run arena replay --robot assets/unitree-g1 path/to/other.xml --motions my_clips/            # 多个机器人并排
uv run arena replay --ui web --motions ... --fps 50                        # 网页；所有片段重采样到 50 fps
```

### 7. 实时演示（show）

```bash
uv run arena show                                                           # ROS2 相机、PEAR、站位触发，打开 http://localhost:8080
uv run arena show --source webcam:0 --perception mediapipe --trigger auto   # 直连摄像头，CPU 感知，不分回合
uv run arena show --source "video:$HOME/下载/dance.mp4" --trigger auto     # 视频按自身帧率循环
uv run arena show --policy assets/agibot-x2-ultra-mm/policies/x2_all_A      # 换成 MorphMimic
uv run arena show --host 0.0.0.0 --port 8090                                # 局域网其他机器也能访问 / 换端口
```

大部分参数的默认值来自 `config/live.yaml`，也就是页面顶栏「控制面板」保存的配置。命令行参数只覆盖这一次运行，不会写回文件。

### 8. 没有摄像头时测试整条链路

```bash
uv run arena show --trigger auto \
  --source replay:assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz
uv run arena play \
  --source replay:assets/agibot-x2-ultra/motions/test/dance_hiphop_james_brown_R_002__A313_M.npz
```

`replay:` 源直接读取已有的参考轨迹，验证「x2motion 子进程 → 策略 → 网页」是否通。打开页面几秒后状态变为「实时跟踪」即正常。

### 9. 墙来了（play）

```bash
uv run arena play                                                  # ROS2 相机、PEAR，打开 http://localhost:8080
uv run arena play --source webcam:0 --perception mediapipe         # 直连摄像头，CPU 感知
uv run arena play --holes ~/my_holes                               # 用另一套空隙库
```

- 网址加 `#capture` 直接打开采集页。
- 打开画中画左上角的「录像」开关后，每次热身、每局游戏、每次采集都会自动录像，存到 `recordings/{热身,游玩,采集}/`。
- 管线参数沿用 show 保存的 `config/live.yaml`。play 自己只有输入源、感知方案、策略和空隙库四个选项。

### 10. 计算端与仿真端分到两台机器（show --split）

```bash
source ~/.cache/x2u/ros2/install/setup.bash                        # 先构建 x2motion/ros2（x2motion/ros2/build.sh）
.venv-ros/bin/arena show --split compute --source webcam:0         # 计算端：感知、会话、脚锁、策略
ros2 run x2u_show sim_node                                         # 仿真端：物理和网页（PATH 上要先有 .venv-ros 的 python3）
ros2 launch x2u_show show.launch.py compute_args:="--source webcam:0"   # 或者用 launch 一次起两端
```

这需要 `PolicyArena/.venv-ros`，一个能导入 ROS2（rclpy）和 policy_arena 的环境。它不由 `setup.sh` 创建，要单独准备。两端的命名空间要一致，例如 `--ros-args="-r __ns:=/x2u/show2"`。launch 的参数（`compute:=false`、`sim:=false`、`dds_ip:=...`）见 `x2motion/ros2/src/x2u_show/launch/show.launch.py` 的说明。

### 11. 开发相关

```bash
uv run pytest -q                       # 测试（缺少 morphmimic / supermimic_ws 原仓库的一致性检查会跳过）
uv run ruff check src                  # 代码检查
node tests/show_client.test.cjs        # 前端测试（另有 replay_client、web_client），需要先装 jsdom
uv run python tests/native_smoke.py    # 原生窗口冒烟测试：开几秒窗口，需要显示器

# 重新导出策略或场景（需要对应的原仓库，详见 README）
~/桌面/supermimic_ws/supermimic/.venv/bin/python -I tools/export_supermimic_x2.py RUN_DIR/actor.pt \
  --out assets/agibot-x2-ultra/policies/NAME --note "说明"
python tools/export_x2_mm_scene.py --out assets/agibot-x2-ultra-mm   # 在 MorphMimic 的 .venv-export 里运行
```

---

## 二、参数参考

“默认”一栏写“—”，表示不加这个参数就不启用；写 `live.yaml` 的，默认值来自 `config/live.yaml`，括号里是当前文件里的值。如果没有这个文件，会改用 `show/livecfg.py` 里的内置默认值，其中 7 项不同：`--floor ankle`、`--heading start`、`--min-knee-deg 30`、`--root-translation` 开、`--foot-swing-gain 1.3`、`--latency-mode legacy`、`--round-s 500`。

### `arena view`

| 参数 | 默认 | 作用 |
|---|---|---|
| `--policy` | — | 一个或多个策略（写法见开头），网页模式可以不给、在页面里添加 |
| `--motions` | — | 一个或多个动作目录（递归）/ 文件：npz、GMR pkl、Unitree csv |
| `--clip` | 第一段 | 开始时播放的片段名：文件名（不含扩展名）；不同子目录有同名文件时写相对路径，如 `a/walk` |
| `--ui` | `auto` | `native` 原生窗口；`web` 网页；`auto` 有显示器时用原生窗口 |
| `--layout` | `side` | `side` 横向排开；`overlay` 重叠 |
| `--spacing` | `1.5` | 并排时机器人间距（m） |
| `--on-end` | `loop` | 片段结束后：`loop` 重播；`next` 下一段；`stop` 停止 |
| `--reset-on-fall` | — | 跌倒后立即结束这段 |
| `--fall-height` | 机器人的 `metrics.fall_height` | 覆盖跌倒判定的高度阈值（m） |
| `--fall-tilt` | 机器人的 `metrics.fall_tilt` | 覆盖跌倒判定的倾斜阈值 |
| `--host` | `127.0.0.1` | 网页监听地址，默认只允许本机访问；`0.0.0.0` 让局域网其他机器访问（它们也能浏览、导入本机文件，只在可信网络中使用） |
| `--port` | `8080` | 网页端口 |
| `--lang` | `zh` | 网页初始语言，`zh` / `en`，页面里也能切换 |
| `--file-dialog` | `auto` | 网页里添加文件时用系统对话框（`native`，zenity / kdialog）还是页面里的文件浏览器（`web`）；`auto` 只对本机浏览器用系统对话框 |
| `--font-size` | `0` | 原生窗口面板字号，0 按屏幕 dpi |
| `--plots` | — | 原生窗口一开始就显示奖励曲线（运行中按 P 切换） |

### `arena eval`

所有片段都从第一帧开始、确定性地跑完。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--policy` | （必填） | 一个或多个策略 |
| `--motions` | （必填） | 一个动作目录或文件 |
| `--clips` | 全部 | 只跑这些片段（按名字，同 `view --clip`） |
| `--limit N` | — | 只跑前 N 段 |
| `--workers N` | `1` | 并行进程数，每个进程负责一段动作 |
| `--out` | — | 写出 CSV：每段动作、每个策略一行，包含全部指标；某个策略中途出错（如动作含 NaN）时该行 `error` 列记录原因、指标截至出错，其余照常跑完 |
| `--reset-on-fall` | — | 第一次跌倒就结束这一段，剩下的步数记 0 分（基准评测协议） |
| `--fall-height` / `--fall-tilt` | 机器人的设置 | 同 `view` |

### `arena info`

| 参数 | 默认 | 作用 |
|---|---|---|
| `--policy` | — | 打印策略：格式、控制周期、关节、action scale、每组输入的项 |
| `--robot` | — | 打印机器人（可写 `路径:变体`）：步长、关节、执行器、质量、指标阈值、变体 |
| `--motions` | — | 在第一段动作上拼出观测，和模型的输入维度逐组对比 |

### `arena snapshot`

离屏渲染，没有显示器时设 `MUJOCO_GL=egl`。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--policy` / `--motions` / `--clip` | — | 同 `view` |
| `--at` | `3.0` | 截图时刻（s），可写多个 |
| `--out` | `snapshot.png` | 输出文件；多个时刻时文件名加 `_t<秒>` |
| `--layout` / `--spacing` | `side` / `1.5` | 同 `view` |
| `--width` / `--height` | `1280` / `720` | 图像尺寸（像素） |
| `--azimuth` | 并排 160，单个 135 | 相机方位角（度） |
| `--elevation` | `-12` | 相机俯仰角（度） |
| `--distance` | 按机器人个数自动 | 相机距离（m） |

### `arena replay`

只做运动学，不跑物理、不需要策略。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--motions` | — | 一个或多个动作目录 / 文件 |
| `--robot` | 第一个动作路径上级的 `robot.yaml` | 一个或多个机器人：目录、`robot.yaml` 或 MJCF，可写 `路径:变体` |
| `--clip` | 第一段 | 开始时播放的片段名 |
| `--fps` | 各片段自己的帧率 | 把所有片段重采样到这个帧率 |
| `--ui` / `--layout` / `--spacing` / `--on-end` | 同 `view` | |
| `--host` / `--port` / `--lang` / `--file-dialog` / `--font-size` | 同 `view` | |

### `arena show`

带 `live.yaml` 的项也能在页面「控制面板」里改，改完会保存回 `config/live.yaml`。各项的详细说明见 [README](../README.md#实时演示arena-show) 和 `uv run arena show -h`。

**输入与感知**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--source` | `ros` | `ros[:话题]`（默认话题 `/x2u/camera/image_raw/compressed`，没人发布时会在本机启动相机节点 x2u-camera）；`webcam:N` 或 `webcam:/dev/...`（直接打开摄像头）；`video:路径`（按自身帧率播放）；`replay:NPZ`（x2motion 片段） |
| `--camera-capture` | `1280x1024` | `webcam:` 源的采集模式（MJPG 宽x高），之后缩到 640 宽 |
| `--perception` | live.yaml（`pear`） | `mediapipe`（CPU）或 `pear`（GPU，约 3 GB 权重） |
| `--allow-cpu` | — | 没有 CUDA 时允许 PEAR 用 CPU（很慢） |
| `--loop-video` | 开 | 视频播完从头开始；`--no-loop-video` 关闭 |
| `--x2u-python` | `$X2U_PYTHON`，否则 `../x2motion/.venv-live/bin/python` | x2motion 子进程用的 Python |

**策略**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--policy` | live.yaml（`x2_gencoord_13k`） | 跟踪策略；MorphMimic 是 `assets/agibot-x2-ultra-mm/policies/x2_all_A` |
| `--symmetric` | live.yaml（开） | 对称推理：策略和它的镜像取平均，左右严格对称，每步多一次推理 |

**视角校正**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--camera-calib` | live.yaml（`auto`） | 现场相机标定：`auto`（存在 `x2motion/calibration/camera/camera.yaml` 时使用，仅实时源）、`off` 或 yaml 路径；启用时取代下面三项 |
| `--camera-pitch-deg` | `0` | 相机向下倾斜（度） |
| `--camera-roll-deg` | `0` | 相机绕光轴旋转（度，正值为右侧向下） |
| `--camera-hfov-deg` | `70` | 相机水平视场角（度），决定根平移的尺度 |
| `--level` | live.yaml（`auto`） | 重力校准：`com` 开场按重心校平；`off` 关；`auto` 无相机标定时用 `com` |
| `--floor` | live.yaml（`calib`） | 骨盆高度：`ankle` 最低的脚踝贴地；`calib` 用画面里的地面线（PEAR） |
| `--heading` | live.yaml（`camera`） | 朝向归零：`camera` 面向相机即前方；`start` 以第一帧朝向为前方 |

**运动稳定**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--foot-lock` | live.yaml（开） | 脚锁：落地的脚锁在原地放平，重解腿部，重心放到脚上 |
| `--min-knee-deg` | live.yaml（`15`） | 脚锁时双脚支撑的最小屈膝（度），也是站姿的屈膝；0 关闭 |
| `--root-translation` | live.yaml（关） | 跟随走动：人走几步，机器人用生成的步子跟过去 |
| `--kick-assist` | live.yaml（开） | 踢腿辅助：抬脚门控、收腿落位、原位锁回 |
| `--foot-swing-gain` | live.yaml（`1.2`） | 单脚支撑时摆动腿的髋屈放大倍数，1 关闭 |

**时延与平滑**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--lookahead` | live.yaml（`11`） | 前瞻帧数（每帧 20 ms），0 表示策略的完整窗口（SuperMimic 46，MorphMimic 10） |
| `--smoothing` | live.yaml（`1`） | 参考平滑的高斯 σ（帧），`0`–`3` |
| `--latency-mode` | live.yaml（`preview`） | `legacy` 等齐未来帧再平滑（多 3σ+1 帧时延）；`preview` 用已到的帧平滑，不加时延 |
| `--extra-buffer` | live.yaml（`0`） | 抗抖缓冲，0–25 帧 |

**演出流程与安全**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--trigger` | live.yaml（`zone`） | `zone` 站进站位区约 1.5 s 或按开始按钮；`button` 只用按钮；`auto` 不分回合、一直跟随 |
| `--round-s` | live.yaml（`60`） | 每回合时长（s），0 不限时；play 的热身也用这个时长 |
| `--lost-stand-s` | live.yaml（`1`） | 人丢失多久后回到站姿（s），0 保持最后的姿势 |
| `--zone` | live.yaml（`off`） | `feet`：只在双脚处于开场位置 1 m 方框内时跟随（PEAR） |
| `--zone-file` | `default` | 站位区文件，默认 `x2motion/calibration/actor_zone/actor_zone.yaml`（用 x2u-calib 标定） |
| `--zone-tuning` | `default` | 站位区参数文件 `actor_tuning.yaml` |

**网页与部署**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--host` | `127.0.0.1` | 网页监听地址；`0.0.0.0` 让其他机器访问 |
| `--port` | `8080` | 网页端口 |
| `--lang` | `zh` | 网页语言 |
| `--file-dialog` | `auto` | 选择视频文件时用系统对话框还是页面文件浏览器 |
| `--camera-fps` | `20` | 发给页面的摄像头画面帧率 |
| `--camera-width` | `640` | 发给页面的摄像头画面长边（像素） |
| `--split` | `off` | `compute`：本机只做计算端，物理和网页在 ROS2 仿真端（见场景 10） |
| `--ros-args` | — | `--split compute` 时计算节点的 ROS 参数 |

### `arena play`

管线的其余设置都沿用 `config/live.yaml`（show 页面保存的配置）。play 的游戏和采集只用页面按钮开始、不限时；热身的时长取 `round_s`。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--source` | `ros` | 同 `show` |
| `--perception` | live.yaml（`pear`） | 同 `show` |
| `--policy` | live.yaml（`x2_gencoord_13k`） | 同 `show` |
| `--holes` | `PolicyArena/play_holes` | 空隙库：每个等级一个文件夹（`easy` / `normal` / `hard`） |
| `--x2u-python` | 同 `show` | |
| `--host` | `127.0.0.1` | 网页监听地址 |
| `--port` | `8080` | 网页端口 |

---

## 三、输出位置

路径都相对 `PolicyArena/`。

| 位置 | 内容 | 由哪个命令产生 |
|---|---|---|
| `config/live.yaml` | show / play 的默认配置 | show 页面的「控制面板」保存 |
| `recordings/camera-<UTC 时间>-<哈希>.mp4` | show 的摄像头录像（勾选「摄像头录制」时） | `show` |
| `recordings/{热身,游玩,采集}/<本地时间>.mp4` | play 的自动录像（打开画中画上的「录像」开关时） | `play` |
| `play_holes/{easy,normal,hard}/NAME.{npz,png}` | 空隙：姿态和墙面图 | `play` 的采集页保存 |
| `play_holes/ranked.json`、`leaderboard.json` | 排位关卡和排位榜 | `play` |
| `--out` 指定的 CSV | 评估对比表 | `eval` |
| `--out` 指定的 PNG | 截图 | `snapshot` |
| 浏览器下载 | 「导出诊断」/「导出检查」的 JSON | `view` / `replay` / `show` 的网页 |

`recordings/` 里的内容不进 git。录像转成 MP4 需要服务端安装 FFmpeg。

## 四、环境变量与配置

| 名称 | 作用 |
|---|---|
| `X2U_PYTHON` | x2motion 子进程用的 Python，优先级低于 `--x2u-python` |
| `MUJOCO_GL=egl` | 没有显示器时离屏渲染（`snapshot`） |
| `DISPLAY` / `WAYLAND_DISPLAY` | `--ui auto` 据此决定用原生窗口还是网页 |
| `UV_DEFAULT_INDEX` | pypi.org 连不上时临时换镜像，例如 `https://mirrors.aliyun.com/pypi/simple/` |
| `config/live.yaml` | show / play 的默认配置；未知的键和非法的值会被忽略并给出警告 |
| `assets/<机器人>/robot.yaml` | 机器人模型、策略默认接口、指标阈值、物理变体 |
| `x2motion/calibration/camera/camera.yaml` | 现场相机标定（`--camera-calib auto` 时使用） |
| `x2motion/calibration/actor_zone/actor_zone.yaml` | 站位区（`--trigger zone`、画中画的站位区叠加） |
