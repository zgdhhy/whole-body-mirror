# Policy Arena · 策略练武场

把训练好的动作跟踪策略、机器人模型和参考动作放到同一个 MuJoCo 场景里：看策略怎么跟踪、几个策略谁跟得好、同一个策略换个机器人（或同一机器人的物理变体）、换一批动作还行不行。

![并排对比](docs/side.png)

*同一段 LAFAN1 动作上的两个 SuperMimic 检查点（橙：8 万次迭代，绿：2 万次迭代），蓝色半透明是各自的参考动作。*

- **策略**：直接指定 SuperMimic 导出的 `.onnx` 路径，接口（关节顺序、默认姿态、action scale、观测布局）由 `robot.yaml` 和模型输入维度推出来；也支持 TorchScript 和 Python 插件，需要时用 yaml 覆盖任意一项。
- **机器人**：任意 MJCF（带自由关节的浮动基座）；`robot.yaml` 可选，可以定义物理变体（质量、摩擦、执行器增益……）做鲁棒性测试。
- **参考动作**：一个目录（递归）或单个文件，支持 npz（BeyondMimic / SuperMimic 布局或通用布局）、GMR 的 pkl、Unitree 风格 csv；帧率不同会自动重采样到策略的控制频率。片段名是文件名（不含扩展名）；不同子目录里有同名文件时，这些片段改用相对目录的路径区分（如 `a/walk`、`b/walk`）。
- **物理**：纯 MuJoCo（CPU），每个 agent 一个独立的物理世界，机器人之间不会相撞，不同机器人可以同场。
- **前端**：原生 MuJoCo 窗口（键盘）或浏览器（viser，可在运行时通过文件或目录路径导入）。
- **指标**：SuperMimic / BeyondMimic 的跟踪奖励项、Appendix F 归一化回报、身体位置误差、跌倒时刻；`arena eval` 批量出对比表。
- **动作回放**：`arena replay` 只要机器人和动作、不要策略，逐帧摆出参考动作，检查超关节限位、穿地和自碰撞（见[动作回放](#动作回放不需要策略)）。
- **实时演示**：`arena show` 把摄像头（或视频）经 x2motion 实时重定向到 X2 Ultra，由 SuperMimic 或 MorphMimic 在仿真里跟踪，网页里同时显示摄像头画面和重定向鬼影（见[实时演示](#实时演示arena-show)）。

## 安装

```bash
cd PolicyArena
uv sync                       # mujoco, onnxruntime, viser, ...
uv sync --extra torch         # 需要 TorchScript 策略或用 torch 的插件时
```

pypi.org 连不上时临时指定镜像：`UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ uv sync`。

## 快速上手

全部命令、常用场景和参数表见 [命令参考](docs/commands.md)。

使用 `--policy` 指定策略文件或目录，使用 `--motions` 指定动作文件或目录。相对路径以运行命令的目录为基准，`~` 可以展开为用户目录。

```bash
# 两个策略，原生窗口
uv run arena view \
  --policy assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx \
           assets/unitree-g1/policies/lafan1_8h_20k/lafan1_8h_20k.onnx \
  --motions assets/unitree-g1/motions/test

# 网页诊断
uv run arena view --ui web \
  --policy assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx \
  --motions assets/unitree-g1/motions/test/lafan1.npz

# 同一个策略运行在更重的机器人上
uv run arena view \
  --policy "assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx@:heavy" \
  --motions assets/unitree-g1/motions/test

# 批量评估
uv run arena eval \
  --policy assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx \
  --motions assets/unitree-g1/motions/test --workers 8 --reset-on-fall --out cmp.csv

# 检查模型接口
uv run arena info \
  --policy assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx \
  --robot assets/unitree-g1 --motions assets/unitree-g1/motions/test

# 离屏截图，无显示器时可加 MUJOCO_GL=egl
uv run arena snapshot \
  --policy assets/unitree-g1/policies/lafan1_8h_80k/lafan1_8h_80k.onnx \
  --motions assets/unitree-g1/motions/test --at 2 5 --out shot.png
```

### AgiBot X2 Ultra

`assets/agibot-x2-ultra/` 是 x2motion 重定向、supermimic（`supermimic_ws`）训练所用的同一个 X2 Ultra 模型（`x2_ultra.xml`，URDF v1.3.0，头部两个关节焊死，29 关节）：
`scene.xml` 由 `supermimic_ws/supermimic/src/supermimic/scripts/export_arena_robot.py` 从 mjlab 训练场景导出（执行器 kp、仿真参数与训练一致，逐字段校验到 1e-9），
`robot.yaml` 的 `source.sha256` 记录源模型哈希，网格与 x2motion 的副本逐字节相同；`tests/test_x2_ultra.py` 在三个项目同时存在时检查三者一致。
`motions/test/` 是从 x2motion 训练集 `bones_gmr-v1` 原样切出的 5 段片段。

```bash
uv run arena replay --motions assets/agibot-x2-ultra/motions/test                  # 自动找到上级的 robot.yaml
uv run arena replay --ui web --motions ~/桌面/x2motion/output/live_sessions --robot assets/agibot-x2-ultra
uv run arena view --policy path/to/x2_policy.onnx@assets/agibot-x2-ultra --motions assets/agibot-x2-ultra/motions/test
```

x2_ultra.xml 或 X2 跟踪任务配置变了就重新导出（同时按 x2motion 的 ADR 0004 重新复制并更新哈希）：

```bash
cd ~/桌面/supermimic_ws/supermimic
uv run src/supermimic/scripts/export_arena_robot.py \
  --motion-file ~/桌面/x2motion/output/sets/bones_gmr-v1/packed --out ~/桌面/PolicyArena/assets/agibot-x2-ultra
```

策略参数支持 `策略路径@机器人路径:变体` 和 `策略路径@:变体`。一个目录包含多个模型文件时，指定要运行的模型文件路径，或在目录中提供 `policy.yaml`。

网页服务随当前测试会话启动。在自己的终端中指定要测试的策略运行命令，终端保持打开时进行推理、仿真和网页诊断。按 `Ctrl+C` 或关闭该终端会结束整个测试进程，并关闭网页与场景服务。页面中的暂停按钮用于临时暂停这次会话，继续播放即可恢复。下一次测试时重新运行命令，浏览器可继续使用同一个端口。

## 动作回放（不需要策略）

`arena replay` 是和 `view` 分开的模块（`policy_arena.replay`）：只加载机器人和参考动作，每一帧把动作原样摆到机器人上（只做运动学，不跑物理、不需要策略），用来检查重定向结果、对比同一段动作在不同机器人 / 变体上的样子。

```bash
# 动作在 assets/<机器人>/motions 下时可以不写 --robot，自动使用上级目录的 robot.yaml
uv run arena replay --motions assets/unitree-g1/motions/test

# 指定机器人（目录 / robot.yaml / MJCF，变体写成 路径:变体），可以给多个并排比较
uv run arena replay --robot assets/unitree-g1 path/to/other_robot.xml --motions my_clips/

# 网页（viser），可在页面里添加机器人和动作；--fps 把所有 clip 重采样到同一频率（默认按各自的帧率）
uv run arena replay --ui web --motions assets/unitree-g1/motions/test --fps 50
```

也可以 `uv run python -m policy_arena.replay ...`。

- **逐帧检查**：当前帧超出 MJCF 关节范围的关节数和最严重的关节（角度按度显示）、机器人穿入地面的深度、自碰撞的几何体对数；关节值按动作文件原样显示，不夹到关节范围内。只有 MJCF 允许碰撞的几何体对才会被检测到。
- **整段检查**：加载 clip 时对每一帧做一次运动学 + 碰撞检测（G1 上 8000 帧约 0.06 s），给出超限位、穿地、自碰撞的帧数和最大值，以及根高度范围。
- **原生窗口**按键和 `view` 相同，另外 ↓ / ↑ 是前进 / 后退一帧（会暂停）；右上角是当前帧的检查，右下角是整段检查。
- **网页**：和 `view` 的诊断页面同一套布局和组件（共用 `core/ui/static`）。左侧是片段库；中间是场景，底部浮动控制条带可拖动的时间轴，轴上用三种颜色标出超限位、穿地、自碰撞的区间，旁边有逐帧按钮。场景下方的抽屉有四页：
  - 「检查时间线」：每个机器人一条泳道，三种检查各占一行，点击或拖动即可定位；
  - 「关节」：所选机器人当前帧每个关节的位置、在范围内的位置、上下限、离限位多远，可只看超限的关节；
  - 「问题片段」：所有机器人的问题区间按时间排序，可直接跳转；
  - 「事件」。

  右侧检查器列出机器人（当前帧号、问题数，可显示 / 隐藏 / 移除），并给出所选机器人的当前帧检查（每项带整段走势和播放头）、整段检查、问题片段导航（上一处 / 下一处）和模型信息。「⋯」里可以切换布局、片段结束行为和播放帧率。快捷键：空格播放，`[` / `]` 切片段，`,` / `.` 逐帧，`N` / `Shift+N` 跳到下一处 / 上一处问题，`?` 查看全部。添加机器人和动作的对话框、服务器文件浏览器都和 `view` 相同（`--file-dialog` 同 `view`）；「导出检查」下载当前状态的 JSON。

### 原生窗口按键

MuJoCo 自带查看器已经占用了所有字母和数字键，所以主要用方向键这一类；P、V、O 在 MuJoCo 里切换的可视化选项对一般机器人看不出效果。

| 键 | 作用 | 键 | 作用 |
|---|---|---|---|
| ← / → | 上一个 / 下一个 clip | PgUp / PgDn | 上一个 / 下一个动作目录 |
| 空格 | 暂停 / 继续 | ↓ | 暂停时单步 |
| Enter | 重新开始当前 clip | - / = | 减速 / 加速 |
| Home | 相机跟随开关 | End | clip 结束后：循环 → 下一个 → 停止 |
| P | 奖励曲线（每个 agent 一条线） | V | 显示 / 隐藏参考幽灵 |
| O | 布局：并排 / 重叠 | Tab | MuJoCo 自己的面板 |

右上角的表：`reward 1s` 是最近 1 秒的每步奖励（占满分的比例），`mean` 是本 clip 到目前的平均，`return` 是 Appendix F 的归一化回报（按整段 clip 的帧数归一化，提前结束的部分记 0），`body err` 是以锚点对齐后的身体位置平均误差。

浏览器前端是独立的策略诊断页面：左侧是参考动作片段库，中间是 MuJoCo 场景和可收起的底部面板（曲线、关节、运行记录、事件），右侧检查器列出对比策略并诊断所选策略。右上角的三个按钮分别隐藏 / 展开左栏、底部面板和右栏，检查器里的每一节也可以单独折叠，状态在当前浏览器中记忆。机器人与参考鬼影沿用各 agent 的颜色。「回正视角」把相机放到机器人正前方、稍高处，正对机器人的正面；并排的多个机器人横向排开都在画面里。实时演示（show）只有一个机器人，相机更近，从约 1.3 m 高处以 22° 俯视、距离 1.8 m，对准机器人身体中部（0.65 m），机器人位于画面正中；view 和 replay 保持原来的 3.2 m、18°。

- **片段库**按名称前缀（如 dance、walk）分组，可折叠；当前片段显示播放进度。`/` 聚焦搜索框，Enter 播放第一个结果，↑ / ↓ 在列表中移动。多个动作来源时可在顶部切换。
- **播放与场景**：场景底部的浮动控制条包含播放暂停、上一个 / 下一个片段、倍速、重置、单步；右上角直接切换鬼影、跟随和并排 / 重叠，「⋯」里设置片段结束行为和跌倒即结束。快捷键为 Space、`[` / `]`、R、`.`、`-` / `=`、G、F、L、C，`?` 打开说明。
- **策略诊断**以固定的行显示跟踪奖励、身体误差（最近 1 秒平均）、归一化回报、推理耗时 p95 和最大关节负载，每行带最近一段时间的折线；诊断提示收在一行状态里，点开查看全部。距跌倒阈值在 70% 时提示接近，实际跌倒采用严格大于阈值的条件。奖励分解和身体误差按固定顺序排列，数值约 1 秒平滑。
- **曲线**展示最近 6 秒的多策略奖励和身体误差，纵轴只在数据明显变化后才调整；悬停显示各策略在该时刻的数值。
- **关节**展示实际位置、参考位置、策略目标、误差、速度、执行器输出、负载和软限位越界，默认按关节顺序固定排列，「按误差排序」按点击时的误差排一次。负载达到已知力矩 / 力上限的 95% 时提示，无定义上限显示 `—`。
- **运行数据**包含实际仿真倍率、场景与诊断更新频率、控制周期、物理步长、控制步 p95、接触、法向力、动作变化 RMS、裁剪比例和观测维度。运行结束、切换、移除和手动重置前的结果会归档，显示最近 30 条；右上角「导出诊断」下载当前数值、历史曲线、阈值、单位和运行记录的 JSON。
- **添加策略 / 添加参考动作**是两个独立的对话框（片段库和策略列表旁的「+」），各自记住最近使用的路径，服务器文件浏览器也分别从上次的目录打开。策略可以填写可选的机器人路径或 `:变体`。片段播放中途添加策略时，当前片段对所有策略从头重新开始，保证大家同时起步、指标可比（回放页添加的机器人直接停在当前时刻）。`--file-dialog web` 使用网页文件浏览器；`auto` 只给本机上的浏览器用系统对话框（对话框弹在运行练武场的机器的屏幕上），其他机器上的浏览器用网页文件浏览器；`native` 在系统对话框可用时总是使用它。
- **语言**在页面右上角切换并在当前浏览器中记忆，启动参数 `--lang en` 设置初始值。网页断线后保留最后一次诊断，显示连接状态并自动重连，未更新的数据会标记为等待刷新。

网页、状态 API、实时数据 WebSocket 和 3D 场景共用 `--port` 指定的端口，内部 Viser 仅监听回环地址。`view` 和 `replay` 默认只监听本机（`--host 127.0.0.1`）。要让局域网里其他机器访问，用 `--host 0.0.0.0`（或本机的局域网地址）；这时它们也能浏览并导入这台机器上的任意文件（pkl 会用 pickle 加载，可以执行代码），只在可信网络中这样做。为防 DNS 重绑定，网页只响应用 IP 地址、`localhost`、本机主机名（也可加 `.local`）或 `--host` 指定的名字访问的请求。`GET /api/state` 获取数值快照，`GET /api/live` 建立实时连接，`POST /api/command` 接收控制命令，`GET /api/files` 提供文件选择，`GET /api/report` 导出诊断。

## 实时演示（arena show）

`arena show` 将摄像头或视频送入 **x2motion**，经 PEAR 或 MediaPipe 感知和 GMR 逆解，形成 50 Hz 的 X2 参考帧。**SuperMimic**（默认 `x2_gencoord_13k`）或 **MorphMimic** 跟踪参考，驱动 MuJoCo 中的机器人。左栏显示摄像头画面、输入设置和会话状态，中间的半透明鬼影显示参考，右栏显示策略诊断。

```bash
uv run arena show   # ROS2 Humble 相机输入、PEAR、站位触发，打开 http://localhost:8080
uv run arena show --source webcam:0 --perception mediapipe --trigger auto   # 直连摄像头，CPU 感知
uv run arena show --source "video:$HOME/下载/dance.mp4" --trigger auto     # 视频按自身帧率循环
uv run arena show --source replay:assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz --trigger auto
```

- **控制面板与默认配置**：顶栏「控制面板」按钮打开居中的弹窗（背景虚化），只放现场真正要做选择、改了有可见效果的 18 项，按要解决的问题分组：视角校正（相机标定、重力校准、地面高度、朝向归零）、运动稳定（脚锁、最小屈膝、对称推理、根节点平移、踢腿辅助、摆动放大）、时延与平滑（前瞻、参考平滑、平滑方式、抗抖缓冲）、演出流程与安全（回合触发、回合时长、丢人回站姿、区域守卫），另有画面与记录。「踢腿辅助」一个开关同时控制抬脚门控、收腿落位和原位锁回。其余内部机制（重心平衡、前后对齐、锁位跟随、图像脚接触、重力校准的静止判定与持续微调、关键点平滑、入场过渡、跌倒停顿等）固定在验证过的默认值，不再出现在面板和 `live.yaml` 里；旧文件里的这些键读取时直接忽略，旧的 `foot_gate` 自动迁移为 `kick_assist`。上方的流程图是 摄像头 → 动捕 → 重定向 → 参考整形 → 策略，显示各阶段的实时状态；选中一项时，图上标出它作用的阶段，右侧说明它做什么、改成当前值有什么效果、是立即生效还是需要重启 x2motion 子进程。需要重启的修改先暂存，点「应用并重启」一次性生效；「保存为默认」写入 `config/live.yaml`。`arena show` 和 `arena play` 启动时都从这个文件读默认值（play 的游戏和采集只用页面按钮开始、不限时，热身用这里的回合时长），命令行参数只覆盖一次运行。文件不存在时用 `show/livecfg.py` 里的内置默认值，坏值和未知项会警告后忽略。注意内置默认值和仓库里的 `live.yaml` 有几项不同（`live.yaml` / 内置）：地面高度 `calib` / `ankle`，朝向归零 `camera` / `start`，最小屈膝 15 / 30，跟随走动 关 / 开，摆动放大 1.2 / 1.3，平滑方式 `preview` / `legacy`，回合时长 60 / 500 s；本文其余地方说的默认值都指 `live.yaml`。配置项的定义、说明和取值范围都在 `show/livecfg.py`。左栏只选输入源、姿态估计和画面叠加，并显示采集、动捕与重定向的状态；右栏只选策略，并显示策略执行的状态。
- **x2motion 子进程**使用 `../x2motion/.venv-live/bin/python`，可用 `$X2U_PYTHON` 或 `--x2u-python` 覆盖。参考帧和统计走主 socket，JPEG 预览走独立 socket，拥塞时只保留最新的待发图片。退出 arena 会关闭子进程。`replay:` 源用 NumPy 读取已有参考轨迹，可用于无摄像头测试。
- **参考平滑和抗抖缓冲**在「控制面板」的「时延与平滑」中可调。默认高斯 σ=1，平滑方式默认 `preview`（低时延平滑）：用已有的前瞻帧做平滑，不额外等待。换成标准平滑 `legacy` 时，σ 为 0、1、2、3 分别额外等待 0、80、140、200 ms。抗抖缓冲可加 0–25 帧，右栏「时延构成」显示设置与总体时延。
- **入场与恢复**。默认通过 PEAR 的标定站位或播放栏开始一轮。进入时以人的当前朝向为前方，约 0.5 s 过渡到实时参考。丢失状态持续至 `--lost-stand-s`（默认 1 s）后回到站姿。跌倒后短暂停留，再回到站姿。
- **站姿的屈膝**：机器人等人时的站姿，膝盖正好弯「最小屈膝」这么多（`footlock.bend_stand`：重新求髋和踝的 pitch，脚掌保持放平，重心沿朝向保持在站姿原来的位置，即脚锁平衡的目标 `com_fwd`；骨盆高度由脚贴地决定），和人站直时经脚锁整形后的参考是同一个姿势，进出场不会再在 38° 蹲姿和直腿之间来回切换。设为 0（关闭）时用机器人自带的站姿（膝盖约 38°）。膝盖角会截到膝关节的软限位（X2 最少 6.9°，和脚锁实时整形时 IK 的截断一致），所以 1–6° 都给出 6.9° 的站姿。实测（对称推理开、stand_trim 关，站 15 s）：所有角度左右倾都在 0.03° 以内；前后倾随屈膝单调增加，13k 在 7–15° 约 −0.2～+0.2°，20° 为 +0.7°，30° 为 +1.6°，40° 为 +2.7°，50° 为 +4.0°，12k 趋势相同、整体再前倾约 0.7°。前后这部分由 stand_trim 拉回。在控制面板里修改会立即生效：站着的机器人在 `stand_blend_s`（1 s）内过渡到新站姿，跟随中的机器人下次回站姿时使用新站姿。show 和 play 共用（`show/session.py`），play 启动时从 `config/live.yaml` 读取这个值。
- **对称推理**（默认开）：每步把镜像后的观测也送进策略一次，两次动作镜像后取平均，`a = ½[π(o) + M·π(M·o)]`（`policy_arena/symmetry.py`），策略因此严格左右对称。原因：SuperMimic 训练时没有对称约束，每个检查点都带着自己的左右偏向。13k 在完全对称的站姿上向左倾约 2°、重心左偏约 4 cm，持续的右踝 roll 不对称指令推着它；放进训练环境 mjlab 里结果逐位相同，arena 的观测、动作和物理与训练环境对拍也全部一致，所以这是网络本身的偏向，不是管线问题。镜像映射由模型自动推出（关节按 left/right 配对，pitch 轴保持符号，roll/yaw 轴取反；会校验关节锚点和轴是否对称、默认姿态和 action scale 是否对称），每个观测项声明自己的镜像方式（向量取反 y，角速度取反 x 和 z，rot6d 按 `S·R·S`）。实测（关掉 stand_trim，站立 10 s）：13k 左倾 2.1° → 0.03°，重心左偏 4 cm → 0；屈膝 10° 时后仰 5.4° → 0.06°；12k 屈膝 10° 时的碎步（脚移动 158 cm）→ 5 cm。5 段测试动作的归一化回报：13k 0.818 → 0.834，12k 0.813 → 0.828，都没有跌倒。推理每步 0.7 ms → 1.4 ms。在控制面板里切换立即生效，show 和 play 共用（`ShowCfg.symmetric`）；插件策略、有状态的 TorchScript 或不对称的机器人无法镜像时，记录一条警告并保持关闭。其他命令可以用 `Agent.set_symmetric(True)` 打开。
- **跟随走动**（控制面板「运动稳定」里的「跟随走动」，即 `--root-translation`，默认关，`live.yaml` 里打开或加 `--root-translation`）：人站着做动作时机器人原地跟随；人在画面里走几步，机器人用生成的标准步子跟过去。策略看不到参考的位置，直接跟随走路的参考时，机器人只能走出人的 5–15%。所以由 `show/stepper.py` 闭环：当人踩地的双脚整体离开原来的位置 20 cm 以上，或者人站稳 1 秒后机器人离鬼影超过 25 cm，就把参考里的腿换成生成的步子（先把重心移向支撑脚，再抬脚 6 cm 迈出，落地放平）。每对步子最多前后 20 cm、左右 15 cm，走完一对就按机器人的实际位置重新瞄准，直到相距 8 cm 以内。上半身始终跟人。判断走动看的是脚，不是骨盆，所以踢腿不会被当成走动；如果是纠偏迈步，人一抬脚就立即停下，把腿还给人。真实走路录像上，机器人与人的距离平均从 38 cm 降到 21 cm、最大从 75 cm 降到 47 cm；踢腿高度基本不变（0.91→0.85、0.62→0.57）。关闭后机器人原地表演，人走开它不动，但漂离超过 25 cm 时仍会自己走回中心。开启时，地面上会画出重定向根节点的投影：青绿色圆盘是当前投影点（和蓝色鬼影区分开），渐隐的点是最近 6 秒的投影轨迹，只用于显示。
- **坐标系**：鬼影（参考）固定在相机的坐标系里，show 和 play 共用同一套逻辑（`show/session.py`）。x2motion 给出的人的朝向和位置就是世界坐标：朝向归零选「相机」时，面向相机就是 +x；选「开场」时以第一帧的朝向为 +x，直到重新归零；位置在原点，开了根平移则是人从开始起的位移。进场时不再把这个坐标系转到机器人当时的位置和朝向上，鬼影也不再往机器人身上缓动；站姿同样在原点、面朝 +x，跌倒、出错、丢人后都回到这里。策略的目标与位置无关，机器人跟着动作慢慢漂开时，画面上会看到它离开鬼影，这是真实的跟踪误差。
- **前瞻**：机器人等待多少帧真实的未来参考（控制面板「时延与平滑」里的滑杆，或 `--lookahead`，默认 11 帧 / 220 ms，0 = 策略的整个窗口）。帧数少于策略窗口时，看不到的远端帧用最新一帧顶替，相当于训练里动作片段结尾的情形。SuperMimic 窗口是 46 帧（920 ms），在 5 段测试动作上 11 帧的回报是 0.788，46 帧是 0.817，都没有摔倒。
- **重置到中心**（播放栏按钮或 C）：先把机器人放回场景中心的站姿、朝向前方，场景跟随偏移也清零（和刚启动时一样），再在这个位置上回正视角，然后重新入场。开启根平移时，人此刻的位置就成为新的中心。
- **运行时切换**：页面左栏可切换摄像头（列出 `/dev/video*`）、打开视频文件、切换 MediaPipe / PEAR，这些会重启 x2motion 子进程。子进程出错时，左栏显示错误和重新启动按钮。右栏「切换策略」列出 `assets/*/policies/` 下机器人能播放这路流的策略。新策略在后台加载，换上后机器人回到站姿重新入场，平滑和抗抖缓冲保持不变。
- **播放栏**：空格开始、暂停或继续，S 开始或结束一轮，V 回正视角，M 全屏。视频输入显示播放进度。场景右上角可切换鬼影（G）和相机跟随（F）。

**机器人与策略**：`assets/agibot-x2-ultra-mm/` 是 MorphMimic 训练用的 X2 Ultra（模型 x2t2.5：29 个身体关节 + 头部两个关节，AgiBot 的 RL 执行器，物理步长 5 ms），关节名、轴和身体偏移与 x2motion 的 `x2_ultra.xml` 相同，质量、力矩上限和部分限位不同，所以单独成包；`tests/test_morphmimic_x2.py` 检查这些。x2motion 的参考只有 29 个关节，头部关节在 `robot.yaml` 的 `untracked_joints` 里，参考缺省时保持默认姿态。策略是 MorphMimic `deploy/export_onnx.py` 导出的 `policies/x2_all_A/{policy.onnx, x2.json}`（`logs/latest.pt`，6 万次迭代），由插件 `policies/morphmimic_policy.py` 构造观测（移植自 MorphMimic `deploy/sim2sim/obs.py`，测试逐项比对到 1e-5）；它也能在 `view` / `eval` 里跑普通动作片段：

```bash
uv run arena view --policy assets/agibot-x2-ultra-mm/policies/x2_all_A --motions assets/agibot-x2-ultra/motions/test
```

重新导出（MorphMimic 的模型或检查点变了）：

```bash
cd ~/桌面/morphmimic
UV_PROJECT_ENVIRONMENT=.venv-export uv sync --frozen --group export
UV_PROJECT_ENVIRONMENT=.venv-export uv run --frozen --group export python -m deploy.export_onnx logs/latest.pt /tmp/x2_all_A
cp /tmp/x2_all_A/* ~/桌面/PolicyArena/assets/agibot-x2-ultra-mm/policies/x2_all_A/
UV_PROJECT_ENVIRONMENT=.venv-export uv run --frozen --group export python \
  ~/桌面/PolicyArena/tools/export_x2_mm_scene.py --out ~/桌面/PolicyArena/assets/agibot-x2-ultra-mm
```

场景导出只构建 MorphMimic 环境的场景（CPU，不需要训练数据），并用它自己的 `check_same_model` / `check_fk` 确认与训练模型一致。

**SuperMimic 策略**：`assets/agibot-x2-ultra/policies/` 下是 supermimic_ws 训练的 `SuperMimic-GenCoord-X2` 两个检查点（8192 环境）：`x2_gencoord_12k`（运行 `2026-11-20_02-18-27`，约 1.2 万次迭代）和 `x2_gencoord_13k`（`2026-11-20_10-46-29/final`，从前者续训 1000 次迭代）。actor 看的是 gencoord 状态（`rep_state`：骨盆高度、重力、机体系线 / 角速度、q、qd）和 10 帧、间隔 5 帧的参考（`goal`：每帧 [q, qd]，再加 10 个相对机器人根部的参考根朝向 rot6d），`supermimic` 布局按输入名 `rep_state` / `goal` 认出来。参考窗口看到 t+45 帧，设置 `--lookahead 0` 时使用完整的 46 帧前瞻（920 ms）。

```bash
uv run arena show --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k
uv run arena eval --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test --workers 2
```

重新导出（只用 actor.pt，不需要训练环境；导出后用 onnx 参考实现与 torch 逐项比对）：

```bash
~/桌面/supermimic_ws/supermimic/.venv/bin/python -I tools/export_supermimic_x2.py RUN_DIR/actor.pt \
  --out assets/agibot-x2-ultra/policies/NAME --note "说明（迭代次数等）"
```

## 墙来了（arena play）

`arena play` 是建在 show 之上的小游戏：一堵墙从相机坐标系的正前方（+x，也就是面向相机的人看的方向）8 m 处，沿着穿过原点（站姿和鬼影所在处）的固定路线迎面过来，不随机器人转向或挪动，墙上有一个机器人姿势形状的空隙，玩家对着摄像头做出这个姿势，机器人跟着做，从空隙中穿过去。实时跟踪（x2motion 子进程、平滑、前瞻、跌倒恢复）直接复用 show，参数固定为 show 的默认值。机器人只在一局游戏或一次采集进行时跟随玩家（show 的 `button` 回合，不限时）：平时站着待命，点「开始」或「开始采集」后回到中心、看到人就跟上，结束后回到待命。站位标定文件照常加载（PEAR 跟随站在区域里的人，画面上可以画出区域），游戏和采集不会因为有人站进区域而自动开局（热身可以，见下）。

```bash
uv run arena play                                              # ROS2 相机、PEAR，打开 http://localhost:8080
uv run arena play --source webcam:0 --perception mediapipe     # 直连摄像头，CPU 感知
uv run arena play --source replay:assets/agibot-x2-ultra/motions/test/dance_hiphop_james_brown_R_002__A313_M.npz   # 无摄像头测试
```

- **页面**：3D 场景铺满整个页面，机器人在屏幕正中，其余都浮在场景上。三个页面各有自己的 logo、名字和主色：热身是「跟我动」（绿，张开双臂的小人），游玩是「墙来了」（橙，挖出人形的墙），采集是「造墙」（红，取景框里的小人和录制点）。顶栏左边显示当前页面的 logo 和名字，浏览器标签页的标题和图标也跟着切换，底部主按钮用这一页的主色。顶栏正中是三个标签（带 logo）：热身 · 游玩 · 采集（窗口太窄放不下时改为紧跟在 logo 后面）；视图工具在窗口宽度 84em 以下只显示图标；右边是视图工具（图标加两个字：定格、回中、视角、全屏）、跟踪状态按钮（点开可以切换输入源、姿态估计，查看时延、跌倒次数和重定向进程的错误）和快捷键说明。左上角是摄像头画中画（镜像），右上角是「你的轮廓」卡片，两者一样宽（画中画上的「放大」同时缩放两张卡片）。轮廓卡片画出空隙和机器人此刻的轮廓（红色是会撞墙的部分），下方的穿过率条标出 75 / 80 / 90 三条分数线（从服务端读），标题栏右侧是「鬼影」「跟随」两个开关。画中画可以叠加「人体识别」（MediaPipe 画骨架，PEAR 画人物框，锁定在站位区时变绿）和「站位区」（需要 PEAR 和站位标定；画不出来时开关变灰，点它会提示原因）。画中画左上角是自动录像开关，带文字：「录像 关」（灰色空心圆点）、「录像 开」（红框红点），录制中整个按钮变成红底并显示「录像中 0:12」（热身暂停时为「录像暂停」），没有实时摄像头或浏览器不支持时变成虚线灰色（点它提示原因；开着时仍可以点关）。点一下切换并弹出提示说明，状态记在浏览器里；按钮浮在画面上，但不会被录进视频。开着时，一局游戏、一次采集或一次热身开始就自动录下摄像头画面（录的是画中画，含叠加），结束时静默保存为 MP4，按录制的页面分别放进 `PolicyArena/recordings/热身/`、`PolicyArena/recordings/游玩/`、`PolicyArena/recordings/采集/`，文件名是开始时间（如 `2026-11-26_10-42-13.mp4`，同一秒再有一段就加 `-2`）；保存失败也不提示，后台隔几秒静默重试三次。顶部中间只在打墙时出现，显示下一面墙还有多远（墙的图标、逼近条和距离），每面墙的结果卡片出现在它下方。底部只有一条行动条：左边是面板开关（按场景显示设置 / 本局 / 挑选 / 空隙库），然后是页面徽章（当前页面的 logo，外面一圈进度环：热身倒计时、采集时长、本局打了几面墙；进行中徽章外有一圈呼吸光，采集时整个徽章变红），再是当前状态（本局设置、第几面墙、热身倒计时、采集时长等）和提示——提示只在需要你做点什么时出现（走进画面、看不到人、被撞飞、出错等），待命时不再重复主按钮已经说明的事，右边是主按钮（开始 / 结束本局 / 再来一局 / 开始采集 / 停止采集 / 保存；热身时是开始 / 暂停 / 继续，旁边另有「结束」），主按钮带图标（▶ 开始 / 继续，Ⅱ 暂停，■ 结束，● 开始采集，✓ 保存，↻ 再来一局），一局结束后旁边多一个「总结」按钮，可以再打开总结。状态和主按钮之间是一块按页面变化的图示：游玩时是这一局的墙，每面一张小卡（随机关卡还没抽出时是标着等级颜色的虚线问号卡，指定空隙或排位时是空隙缩略图；打完的卡换成评级颜色并写上分数，正在来的那面微微跳动，超过 12 面显示“+N”）；热身和采集时是一把刻度尺（每秒一格，每 10 秒一根长刻度），走过的秒数用页面主色（采集用红色）填上，一个圆点标出现在的位置；采集回看时是候选槽位，选中的帧依次填进去，后面总留一个虚线空槽。一局结束时状态写分数和评级（评级颜色），第二行是下一局的设置。行动条上方是可收起的面板，开局、开始采集时自动收起，整局结束、进入回看时自动展开。面板高度按角卡片底边到行动条之间的空间来定；窗口太矮放不下时，面板展开期间轮廓卡片淡出、摄像头画中画缩小，收起后恢复。面板里所有可滚动的地方都和 show 一样不显示滚动条，旁边一根细轨道随滚动变长（竖向在右侧，横向在底部，内容放得下时不出现）。面板展开时镜头绕着机器人转到正面（机器人面朝你），收起时转回身后看墙：面板 0.8 秒升起或落下，镜头同时慢慢转 2.2 秒（正弦缓动，起停都很柔和，避免看着头晕）；相机按面板（或行动条）上方空出来的高度取景，让机器人正好在空白区中间，空间不够时沿视线后退。运镜过程中和面板展开期间 3D 画面不接受拖动。页面上不再用鼠标悬停提示。
- **游玩**：选「随机」（等级：全部 / 简单 / 普通 / 困难，墙数 1–20）或「指定」（在空隙库里点一个），选速度（慢 0.8 / 中 1.2 / 快 1.8 m/s），开始。开始后先等机器人跟上玩家，墙才出现；每面墙在碰到机器人的那一刻判定：把那一刻的机器人轮廓投到墙面上，得分 = 100 ×（1 − 撞墙面积 / 轮廓面积）；结果图和右上角「你的轮廓」卡片也定格在这一刻的姿势，之后机器人被推得踉跄、被撞飞都不再改变分数和投影。撞墙面积不算空隙边缘 2 cm 以内的部分（重定向和跟踪本身有厘米级抖动，`game.py` 的 `TOLERANCE_CM`）。≥ 90 完美（3 颗星），≥ 80 很好（2 颗星），≥ 75 通过（1 颗星），75 以下撞墙（0 颗星，和撞碎的门槛一致），每面墙的结果卡片上也显示星级；每面墙过后机器人复位到中心、朝向前方（趁结果图显示的 2.5 s 重新跟上玩家），再来下一面墙；最后一面墙过后直接回到待命。墙只用于显示和计分，不参与物理碰撞。
- **撞碎**：墙碰到机器人的那一刻，如果机器人有四分之一以上不在空隙里（穿过率低于 75%，`game.py` 的 `SHATTER_FIT`），墙当场撞碎：这面墙按碰到那一刻的姿势计分（评级为撞墙，结果卡片写“撞碎了！”），墙碎成二三十块碎片（撞击处碎得更细）飞出、落地、弹跳：碎裂先以慢动作播放（头 1 秒 0.45 倍速，到 2.5 秒时恢复正常），碎块落地后留在原地，直到下一面墙出现（且至少展示 3 秒，`scene.py` 的 `DEBRIS_MIN_S`）时才一起淡出、缩小、沉入地面（1.4 秒；最后一面墙撞碎时，一局结束 8 秒后消散）；撞碎后只停 1.5 秒（平时是 2.5 秒，`game.py` 的 `SHATTER_HOLD_S`），机器人复位、重新跟上后下一面墙就来；画面震动一下。机器人立即断开策略输出，关节锁在被撞那一刻的姿势，被一股沿墙前进方向、略向上、向后翻的冲击撞飞，在物理里摔出去（`stage.py` 的 `KNOCK_*`），1.5 秒后复位到中心，接着打下一面墙。碎片只是显示效果，不和机器人发生物理作用。总结里会统计撞碎了几面墙。
- **擦墙**：机器人从空隙里穿过去、但有部位撞到墙（还不到撞碎的四分之一）时，墙不碎、继续往前走：接触的那一刻，和机器人重合的部分按身体部位整块撞下来（每个撞到的部位一块，比重合区域大一圈 4 cm），墙带着缺口继续前进，撞下的墙块往墙来的方向翻滚落地，1 秒后在 0.5 秒内消散。同时断开重定向的输出：机器人不再跟随镜头，参考保持被撞那一刻的姿势，策略照常运行；躯干受到一个沿墙前进方向的短促推力（0.25 秒），撞得越多推得越重（26–38 N·s，`game.py` 的 `PUSH_MIN` / `PUSH_MAX`）。实测 X2 往后踉跄两步、退 0.65–0.83 m，约 1.5 秒站稳（46 N·s 也只是踉跄三步）。底栏提示“撞到墙了”；结果卡片显示完后机器人复位到中心，重新接上镜头。
- **三种结局与后摇**：每面墙在碰到机器人的那一刻判定为三种结局之一：安稳过墙、擦墙、撞碎。三种都会短暂断开重定向输出（机器人不再跟随镜头），各有一段后摇再开始下一面墙：安稳过墙时机器人保持穿墙的姿势原地不动；擦墙时被推得往后踉跄；两种情况墙都继续往前走，越过机器人后逐渐淡出（过机器人 0.6 m 开始淡，2.6 m 消失，`scene.py` 的 `HIDE_PAST` / `GONE_PAST`），结果出来 2.5 秒后机器人复位到中心、重新接上镜头。撞碎时机器人被撞飞，1.5 秒后落回中心但仍不跟随，碎片先慢放约 1 秒，落地停留 2.2 秒后在 0.8 秒内消散，碎片散完（撞碎后 3 秒，`game.py` 的 `SHATTER_HOLD_S`）才开始下一面墙。底栏分别提示“穿过去了！”“擦到墙了！被撞得往后退”“墙碎了，等碎片散去就来下一面”。
- **匹配与排位**：「新的一局」顶部切换两种模式。匹配就是上面的随机关卡 / 指定空隙；排位固定玩「排位关卡」（在空隙库里选中空隙点「加入排位」，按加入顺序排列，速度在排位面板里设定），要填玩家名字，打完一整局才进排位榜（中途结束的不计）。排位关卡存在空隙库文件夹的 `ranked.json`，成绩存在 `leaderboard.json`；关卡或速度一变就开始一张新榜（旧成绩还在文件里，改回原来的关卡又能看到）；把排位关卡里的空隙改到别的等级时，榜单跟着迁移。这两个文件格式不对时按空读取（只警告一次），`leaderboard.json` 坏了会先改名为 `leaderboard.bad-<时间>.json` 再写新榜。榜单每位玩家只算最好的一局。
- **总结**：一局结束（或中途结束）时弹出总结：总分滚动计数后盖章评级，不同档次有不同效果：分数在一个大圆环里，圆环随计数填满；落定时圆环放出一圈冲击波，卡片上扫过一道高光，背景染上这一档的颜色，评级下方是三个星位，赢得的星（完美 3、很好 2、通过 1、撞墙 0）一颗接一颗从上方砸下来：一颗比一颗落得高、个头大、力道重，砸中时冒出金色冲击环和火花，分数环跟着一震，整张卡片被砸得下沉、扭转、压扁再弹回，幅度一次比一次大，第三颗砸下时整屏闪亮（力度表在 `play.js` 的 `SLAMS`）；最后一颗落定后才放彩带和烟花。四档像奖牌，各有自己的配色、星星材质、背景和动画，分越高越隆重：完美（3 颗星）是金牌，深夜蓝背景配缓缓移动的金色光柱，内外两层反向旋转的金色光芒，三颗金星砸完后一顶金色皇冠落到分数环上，卡片金边呼吸发光，三路彩带、七朵烟花、满屏星光，最后金箔飘落；很好（2 颗星）是银牌，深灰蓝背景配冷色光柱，银色分数环和银星，砸星溅起银色火花，银色高光扫过卡片两遍，银色彩带、星光和飘落的银箔，不放烟花（烟花留给金牌）；通过（1 颗星）是铜牌，暖铜配色，铜星落定后卡片轻轻弹两下，暖色光泡从底部升起；撞墙（0 颗星）是砖墙，卡片裂开、抖动，墙的碎块砸落，底部扬起尘土。评级下方有一条“下一颗星”进度条（画 40–100 这一段，75 / 80 / 90 处各有一颗星标，档次越高星越大），随分数计数一起填满，达到的星标点亮，下一颗要拿的星标会闪烁，旁边写还差几分拿到下一颗星（满星时写“满星！”）；每面墙的卡片依次翻入，带这面墙的小星级，最好的一面在缩略图上戴「最佳」徽章并有流光扫过，附结果图和一条到位条：横向是墙到之前的最后几秒，右端的橙色短线是墙，穿过率不低于 90% 的时段显示为绿色，所以末尾那段绿色的长度就是下面写的“提前 X 秒摆到位”；下面是各部位撞墙多少的横条对比（头、躯干、左右臂、左右腿，左右按玩家自己的左右，只比长短不写数字）、几条分析（最好和最需要改进的一面、平均提前多久到位、完全没碰墙的面数）；排位模式还显示名次、是否个人新纪录、比之前最好高多少和排位榜。总结尽量一屏放下（左上分数和按钮，右上逐面墙，下面一排撞墙部位、这一局、排位榜）；窗口太矮放不下时卡片内部滚动，右侧有一根和 show 一样随滚动变长的彩色进度条。底栏的「总结」按钮可以再打开。
- **采集**：点「开始采集」后做动作（最长 60 s），「停止采集」后用时间轴回看：左边是当时的摄像头画面，右边是这一帧做成的空隙预览（绿色时间段是机器人在跟踪）。「选中这一帧」加入候选，每个候选可以单独设等级和膨胀量（0–20 cm，默认 5 cm），「保存」写入空隙库。录的是仿真机器人的实际姿态，所以空隙一定是机器人做得到的姿势。
- **热身**（代码和接口里叫 mocap）：顶栏第一个标签，不打墙；标签顺序是热身、游玩，采集放在最后。底栏有「站定开始」开关（记在浏览器里）：打开并停在热身页时，站位区锁定的人双脚着地（数据流里 x2motion 的图像脚接触，两只脚都大于 0.5）累计 1.5 秒就自动开始热身（`stage.py` 的 `AUTO_STAND_S`），中间离地不超过 0.5 秒不重新计时（原来用 x2motion 的“静止”判定，要求所有关键点几乎不动，在真实站立录像里连续 3 秒一次都达不到）。人刚走进区时 x2motion 重新归零，重力水平和地面在这段时间里对着站着的人重新校准（朝向归零为「相机」时朝向不变）；走进区后的 1 秒内离地不算中断，站稳的进度显示在底栏徽章的进度环上。热身过的人站着不动不会再次触发，离开站位区再回来才行；需要 PEAR 和站位区标定，不可用时底栏写明原因。只在热身页生效，切到别的页面就关掉自动开始。点底部的「开始」，机器人跟着你动一个回合（时长和 show 共用：控制面板里的「回合时长」，即 `config/live.yaml` 的 `round_s`，每次开始热身时重新读取，在 show 里改了保存后 play 不用重启；设为 0 表示不限时，直到按结束，底栏改为正计时；按仿真时间倒数，底部有倒计时和刻度尺）；进行中可以「暂停」（机器人停止跟随，倒计时停住）、「继续」或「结束」，时间到自动结束。切到热身页并不会自动开始；如果正在打一局或正在采集，点开始时会先确认。相机始终在机器人正前方。热身页没有墙，轮廓卡片收成右上角只剩鬼影、跟随两个开关的小条，关卡进度隐藏；底部行动条只显示倒计时（如 `1:20`）。离开热身页或关掉页面就结束热身。自动录像开着时，热身开始就录，暂停时录像跟着暂停，结束时保存。网址加 `#mocap` 直接打开热身页。
- **空隙库**：默认 `PolicyArena/play_holes/{easy,normal,hard}/`（`--holes` 可改）。每个空隙是 `NAME.npz`（`mask` 膨胀后的空隙、`silhouette` 原始轮廓、`dilate_cm`、网格参数、`qpos` 机器人姿态：已移到原点并转成朝 +x）和同名 `.png`（墙面图，空隙透明）。空隙名在整个库里唯一（重名自动加 `-2` 这样的后缀）。页面上可以改等级（移动文件夹）或删除，正在进行的这一局还要用的空隙不能改；手动增删文件后点「刷新」。一局开始时会先读入它要用的全部空隙：随机关卡跳过读不出来的文件，指定空隙或排位关卡里有坏文件时拒绝开局。
- **轮廓**：每个连杆的可视网格预先取 160 个方向上的极值点，每帧投影到墙面再取 40 个方向的极值，得到各连杆凸包轮廓的多边形，栅格化到 1 cm 的墙面网格（3.0 m × 2.4 m）。一帧约 1.6 ms。膨胀是圆盘形的。
- 快捷键：空格定格 / 恢复整个画面，Enter 按底部的主按钮（开始、暂停、结束、保存……），P 收起 / 展开面板，G / F 鬼影 / 跟随，1 / 2 / 3 切换热身 / 游玩 / 采集，C 回中心，V 视角回到默认，M 全屏，Esc 关闭弹层，采集回看时 ← / → 逐帧（Shift 一次 1 秒）、A 选中 / 取消当前帧。网址加 `#capture` 直接打开采集页。

## 模型与本地配置

模型路径上级目录中的 `robot.yaml` 提供机器人模型、策略默认接口、指标阈值和物理变体。也可以在策略 YAML 中用 `robot:` 显式指定机器人路径。

```text
assets/unitree-g1/
  robot.yaml
  scene.xml
  policies/
    lafan1_8h_80k/
      lafan1_8h_80k.onnx
      lafan1_8h_80k.yaml
      lafan1_8h_80k_ts.pt
  motions/
    test/
      lafan1.npz
```

### `robot.yaml`

除 `mjcf` 外都可以省略；只给 MJCF 文件或目录（找 `scene.xml` 或第一个 xml）也能用，其余全部推断。

```yaml
name: unitree_g1
mjcf: scene.xml
root_body: pelvis               # 默认：带自由关节的 body
anchor_body: torso_link         # 锚点观测 / 指标的参考 body（默认 root）
tracked_bodies: [pelvis, ...]   # 指标用的 body（默认整棵树）
default_joint_pos: {".*_knee_joint": 0.3}   # 正则 -> 值，或按关节顺序的列表；默认 keyframe "home" / qpos0
soft_joint_limit_factor: 0.9    # 复位时关节角夹到该比例的关节范围内
add_floor: auto                 # MJCF 没有地面时补一个
name_prefix: ""                 # MJCF 里所有名字的前缀（mjlab 导出的是 "robot/"）

policy:                         # 这个机器人上所有策略的默认接口（可以写 policy yaml 的任意接口项）
  control_dt: 0.02              # 训练时的控制周期（sim dt × decimation），MJCF 里推不出来
  layout: supermimic            # 策略没写 inputs 时怎么拼观测
  action: {scale: auto, offset: default, control: position}
metrics:
  fall_height: 0.25             # 跌倒：根高度和参考相差超过它（m）；--fall-height 可以临时覆盖
  fall_tilt: 0.8                # 或重力投影 z 分量相差超过它
variants:                       # 物理变体，用 机器人路径:VARIANT 或 策略路径@:VARIANT 选
  heavy: {mass_scale: 1.2}                        # 数字，或 {body 正则: 倍数}
  slippery: {friction_scale: 0.5}                 # 所有 geom 的滑动摩擦
  weak_knees: {actuator_kp: {".*_knee_joint": 60}, actuator_kd: 2.0}   # 位置执行器，按关节正则
  damped: {joint_damping: 1.0, joint_armature: {".*": 0.01}}
  v2: {mjcf: scene_v2.xml}                        # 换一个 MJCF；robot.yaml 的其他键（如 metrics）也能覆盖
```

变体只改被仿真的机器人：策略保持它训练时那个机器人（基础版）的接口，所以 `P@:heavy` 是同一个控制器跑在更重的身体上。

### 策略的接口从哪里来

一个策略可以是模型文件（`.onnx`、TorchScript 的 `.pt`，旁边可以有同名 yaml）、一个 yaml、或一个目录（`policy.yaml`，或只有一个模型文件）。没写的项按下面的顺序补齐，后面的覆盖前面的：

1. 内置默认：`control_dt: 0.02`、`layout: supermimic`、`action: {scale: auto, offset: default, control: position}`
2. 策略所属机器人（模型上级目录的配置，或 yaml 里的 `robot:`）`robot.yaml` 的 `policy:` 段
3. 策略自己的 yaml

然后加载时：

| 项 | 没写时 |
|---|---|
| `joint_names` | 机器人 MJCF 的关节顺序（mjlab 也是这个顺序） |
| `default_joint_pos` | 机器人的默认姿态 |
| `action.scale: auto` | mjlab 的约定 `0.25 × 力矩上限 / kp`，从 MJCF 执行器读（位置执行器的 kp，或 `control: pd` 时的 `action.kp`） |
| `inputs` | 由 `layout` 从模型输入维度推出（ONNX 自带；TorchScript / 插件用 yaml 里的 `obs_dims`） |

`supermimic` 布局：`obs_hist` 是 H 帧的 `[q-q0, qd, 基座角速度, 重力投影, 上一动作]`（每帧 3J+6，term-major），`goal` 是 K 个未来参考帧的 `[q-q0, qd, 重力投影, 角速度, 航向系线速度, 高度]`（每帧 2J+10），训练时开了 anchor 观测再加 9 维。J 是策略关节数，H、K 和 anchor 由维度唯一确定，除不尽就报错（说明换了机器人或改了观测设计）。别的框架可以用 `policy.register_layout` 加自己的布局。

> G1 的 `robot.yaml` 显式写了训练时的 action scale：导出的 MJCF 里 kp 只保留了 6 位有效数字（`gainprm="40.1792"`），`auto` 推出的值有 ~1.6e-6 的相对误差，150 步后轨迹差 ~1e-5。写上精确值后，裸 ONNX 和 SuperMimic 导出的完整 policy.yaml 逐位一致（`tests/test_policy.py` 检查）。新机器人导出时把 kp 写全精度，或者在 `robot.yaml` 里给出 scale。

需要时在策略 yaml 里写任意一项覆盖（完整列表见 `src/policy_arena/policy.py` 开头）：

```yaml
name: my-policy                 # 默认：文件名 / 目录名
robot: ../other_robot           # 默认：上级目录的 robot.yaml
variant: heavy                  # 默认跑在哪个变体上
format: onnx                    # onnx | torchscript | plugin（默认按扩展名）
model: policy.onnx
control_dt: 0.02
joint_names: [...]
default_joint_pos: [...]
action: {scale: 0.25, offset: default, clip: null, control: position}   # 或 control: pd + kp/kd（力矩执行器）
obs_dims: {obs_hist: 930, goal: 680}
inputs:                         # 显式给出观测组时不再用 layout；TorchScript 按这里的顺序传参
  obs_hist:
    history: 10
    flatten: term_major         # mjlab 默认；time_major 也支持
    terms: [joint_pos_rel, joint_vel_rel, base_ang_vel, projected_gravity, last_action]
  goal:
    terms:
      - {name: motion_future, frames: 10, features: [joint_pos_rel, joint_vel, root_projected_gravity, root_ang_vel_b, root_lin_vel_heading, root_height]}
```

可用的观测项（`src/policy_arena/obs.py`，可以用 `register_term` 加自己的）：

- 本体：`joint_pos_rel` `joint_pos` `joint_vel(_rel)` `base_ang_vel` `base_lin_vel` `projected_gravity` `root_height` `last_action`
- 参考：`motion_future`（未来 K 帧，特征可选：`joint_pos_rel` `joint_pos` `joint_vel` `root_projected_gravity` `root_ang_vel_b` `root_lin_vel_b` `root_lin_vel_heading` `root_height` `root_pos_rel_heading`）、`motion_command`、`motion_anchor_pos_b`、`motion_anchor_ori_b`
- 每项可加 `scale`、`clip`；处理顺序和 mjlab 一致：计算 → clip → scale → history；history 从旧到新，复位后用第一帧填满。

插件（`format: plugin`）：类签名 `Class(spec, robot, **plugin_args)`，实现 `act(inputs, agent) -> 原始动作`，可选 `reset()`。`inputs` 是声明或由布局推出的观测组；也可以不用它，直接读 `agent.data`（MjData）、`agent.ref` / `agent.frame` 自己拼观测，或者在里面跑循环网络并自己保存隐状态。

### 参考动作

| 格式 | 键 |
|---|---|
| npz（BeyondMimic / SuperMimic） | `fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w`，可选 `joint_names, body_names` |
| npz（通用） | `fps, root_pos, root_quat`(wxyz) 或 `root_rot`(xyzw), `joint_pos` 或 `dof_pos`，可选 `joint_names` 和各速度 |
| npz（mjlab MotionLoader / x2motion 片段） | `fps, root_pos_w, root_quat_w`(wxyz), `joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w, joint_names` |
| pkl（GMR） | `fps, root_pos, root_rot`(xyzw), `dof_pos`（pickle 会执行代码，只加载自己的文件） |
| csv | 每行 `x y z qx qy qz qw q1..qJ`，30 fps，目录里有 `fps.txt` 时以它为准；带表头的 csv（如 manifest）会被跳过 |

有 `joint_names`（动作文件中提供）时按名字映射到机器人关节，缺关节的机器人会被标为不兼容（显示原因，其余 agent 照常）；没有时按机器人关节顺序。缺的速度用差分补。

## 新机器人的配置

用 SuperMimic（mjlab）训练新机器人后，模型和配置满足下面几条，策略就只需要一个 `.onnx`：

1. `scene.xml` 从训练场景导出，仿真参数和训练时一致：timestep、solver iterations、执行器 kp 和力矩上限、armature、摩擦。可视化可不可信主要看这一条；kp 和力矩上限也决定 `scale: auto`（kp 尽量写全精度）。
2. MJCF 里的关节顺序就是训练时的关节顺序（mjlab 默认如此）。
3. 默认姿态写在 keyframe 或 `robot.yaml` 的 `default_joint_pos` 里。
4. `robot.yaml` 写 `policy.control_dt`，以及和训练奖励一致的 `anchor_body` / `tracked_bodies`；`metrics` 的跌倒阈值按机器人尺寸调。
5. 动作重定向到这个机器人，最好带 `joint_names`。

哪一条不满足，就在 `robot.yaml` 的 `policy:` 段（所有策略）或策略的 yaml（单个策略）里显式写出那一项。

SuperMimic 现有的 `scripts/export_arena.py` 还按旧的目录布局输出（`policies/<name>/policy.onnx + policy.yaml`、`robots/<robot>/`）：在导出的机器人目录中补全 `robot.yaml` 的 `policy:` 段，把 `policy.onnx` 改名放进它的 `policies/` 即可；导出的 `policy.yaml` 也可以原样作为同名 yaml 使用。

## 和训练环境对得上吗

`SuperMimic/scripts/check_arena_parity.py` 拿同一个检查点比较练武场（MuJoCo C）和 mjlab（MuJoCo Warp，Appendix F 确定性设置）：

| 检查 | walk1_subject1，1000 步 | fallAndGetUp1_subject1，1500 步 |
|---|---|---|
| 观测（每步用 mjlab 的状态和动作喂练武场） | obs_hist 最大差 5e-7，goal 2e-7 | 3e-6 / 8e-7 |
| 同一状态同一动作走一个控制步 | 关节角差中位数 1.7e-7 rad | 1.8e-7 rad（接触瞬间最大 1e-2） |
| 闭环各跑各的 | 20 s 后根位置相差 < 1 mm；平均奖励 0.936 vs 0.935 | 30 s 后相差 12 cm；0.729 vs 0.727 |

整套 LAFAN1（40 段完整 clip，跌倒即结束）：mjlab 平均归一化回报 0.6070，练武场 0.6089；逐 clip 相差平均 0.003、最大 0.012，相关系数 0.998，步数逐 clip 相同。

对齐时踩到的语义细节（练武场按 mjlab 的做法实现）：复位到第 f 帧后，第一步的跟踪目标和 goal 窗口从 f+1 开始；clip 最后一帧会被跟踪两次，一段 T 帧的 clip 正好 T 步；奖励在物理步之后、目标帧推进之前计算。

## 代码结构

四部分：与策略无关的共享包 `core`，策略练武场（`view` / `eval` / `info` / `snapshot`），动作回放 `replay`，实时演示 `show`（练武场 + x2motion 子进程）。`core` 不引用其他部分，`replay` 只依赖 `core`（不加载 onnxruntime / 策略代码），`tests/test_replay.py` 检查这两条。

```
src/policy_arena/
  core/                共享包（与策略无关）
    robot.py           MJCF + robot.yaml -> 物理模型、关节/执行器映射、软限位、默认姿态、变体、auto action scale
    motion.py          动作文件读取、重采样、目录（懒加载 + LRU 缓存）
    reference.py       clip 映射到机器人、预计算跟踪 body 的 FK（位姿和速度）；LiveRefTrack：边跟踪边增长的环形参考
    stage.py           Stage：并排的 actor、动作目录、clip 切换、共享时钟、布局（练武场和回放都是 Stage）
    clock.py           按真实时间推进 Stage：暂停、倍速、单步、帧率 / 实时倍率统计
    display.py         把所有 actor 的机器人（和参考幽灵）拼成一个只做运动学的显示模型
    diagnostics.py     接触统计、关节范围、穿地 / 自碰撞检测、整段 clip 检查
    math_utils.py      四元数工具（wxyz）
    ui/viewer.py       原生窗口基类：被动查看器、共用按键、叠加层线程、相机跟随
    ui/scene.py        Viser 场景：MuJoCo 几何、世界与灯光、显示模型同步、跟随、最佳视角
    ui/webapp.py       网页运行时基类：内部 viser 场景、仿真循环、状态快照、信号处理
    ui/dashboard.py    同端口 HTTP 服务：页面与静态文件、/api/state、/api/live、/api/command、文件选择、报告导出、场景代理
    ui/control.py      经过校验的通用播放命令（播放、单步、切换片段、设置、可见性、移除、导入）与服务器文件浏览
    ui/panels.py       PIL 叠加面板
    ui/filepicker.py   文件选择（系统对话框 / viser 网页内浏览器）
    ui/static/base.css 网页设计系统：配色、字体、按钮、下拉框、片段库、场景浮动控件、底部抽屉、检查器、对话框、响应式
    ui/static/kit.js   网页共用前端：多语言、下拉框、面板开关、实时连接、片段库、添加对话框与服务器文件浏览、图表工具、图标
  obs.py               观测项注册表、观测组（history / 展平顺序）
  policy.py            策略文件 / yaml、默认值合并、观测布局（supermimic）、ONNX / TorchScript / 插件后端
  agent.py             一个机器人 + 一个策略：复位、控制步（位置执行器或 PD 力矩）
  metrics.py           跟踪奖励项、归一化回报、误差、跌倒
  arena.py             Arena(Stage)：加载策略、跌倒处理、回合记录（与界面无关）
  telemetry.py         带单位的诊断快照、关节负载、接触状态、警告和曲线数据
  ui/native.py         原生窗口（core/ui/viewer.py）+ agent 分数表与奖励曲线
  ui/web.py            诊断网页：core/ui/webapp.py + 诊断快照
  ui/controller.py     通用命令（core/ui/control.py）+ 参考鬼影、跌倒设置、策略 / 动作导入
  ui/dashboard.html    策略诊断页面
  ui/client.js         策略诊断：分数、奖励分解、稳定性、关节负载、曲线、运行记录（共用部分来自 kit.js）
  ui/web.css           策略诊断页专用的少量样式
  ui/i18n.py           文件浏览器之外的中英文对照
  replay/              动作回放（只依赖 core）
    puppet.py          Puppet：按 clip 逐帧摆姿态的机器人 + 逐帧检查
    stage.py           ReplayStage(Stage)：添加机器人（或从动作目录向上找 robot.yaml）、拖动定位
    native.py          原生窗口：逐帧 / 整段检查面板
    web.py             网页：core/ui/webapp.py + 回放命令（逐帧、定位、跳到问题、帧率）+ 检查快照
    static/            回放页面 replay.html / replay.js / replay.css（设计系统和共用前端来自 core/ui/static）
    cli.py             arena replay / python -m policy_arena.replay
  show/                实时演示（练武场 + x2motion）
    bridge.py          x2motion 环境里运行的子进程（摄像头 → 感知 → 逆解 → 参考帧）与二进制协议；顶层只用标准库和 numpy
    link.py            arena 一侧：启动 / 重启 / 停止子进程、读参考帧和画面、健康状态
    session.py         实时参考：抖动缓冲、前瞻延迟、平滑、站姿与入场过渡、相机坐标系（不随机器人对齐）、跌倒
    stage.py           ShowStage(Arena)：一个策略实时跟踪会话的参考
    web.py             网页：core/ui/webapp.py + 会话命令、摄像头画面 WebSocket（/api/camera）
    static/            show.html / show.js / show.css
    cli.py             arena show / python -m policy_arena.show
  play/                墙来了（show 的实时跟踪 + 墙、计分、姿势采集）
    silhouette.py      机器人在墙面上的轮廓：连杆凸包投影、栅格化、膨胀、墙面图
    holes.py           空隙库：每个等级一个文件夹
    game.py            Game（墙的移动与计分）、Capture（录姿态和画面、回看）
    stage.py           PlayStage(ShowStage)：每个控制步后推进游戏和采集
    scene.py           3D 场景里的墙
    web.py             网页：游玩 / 采集命令、墙面视图 WebSocket（/api/play/view）、图片、录像
    static/            play.html / play.js / play.css
    cli.py             arena play / python -m policy_arena.play
  cli.py               arena view / eval / info / snapshot / replay / show / play
```

`policy_arena.robot`、`motion`、`reference`、`math_utils` 是指向 `policy_arena.core.*` 的兼容别名（同一个模块对象），旧脚本（如 `SuperMimic/scripts/check_arena_parity.py`）不用改；新代码直接用 `policy_arena.core.*`。

测试使用 `uv run pytest`。物理、诊断和 HTTP / WebSocket 测试使用内置小机器人，真实 G1 对齐测试和完整 LAFAN1 导入测试在对应本地资源存在时运行。`tests/native_smoke.py` 会开一个原生窗口几秒钟、注入按键。

浏览器客户端交互回归使用 Node.js 和 `jsdom@26`，运行 `node tests/web_client.test.cjs`（策略诊断页）、`node tests/replay_client.test.cjs`（回放页）和 `node tests/show_client.test.cjs`（实时演示页）。也可以将 jsdom 装在临时目录，并通过 `NODE_PATH` 指定其 `node_modules`。覆盖播放状态、快捷键、资源导入入口、语言与字号、移除确认、搜索反馈、单位和错误转义。完整的视觉效果仍需在浏览器中检查。

## 已知限制 / 下一步

- 只支持浮动基座机器人；地形只有平地（MJCF 里有 hfield 时物理可用，浏览器前端不画）。
- 原生窗口里不能运行时导入（MuJoCo 被动查看器换不了模型）；用浏览器前端，或重开窗口。
- 窗口不可见时（锁屏、最小化）MuJoCo 的叠加层调用每次会等 1 s，所以叠加层放在单独线程里，仿真不受影响，但面板会停住。
- 变体是固定的物理改动；还可以继续加：同一 clip 的多次随机扰动（推力、随机化的摩擦 / 质量）、时间轴拖动和逐帧对比、自动挑出两个策略差距最大的片段、导出对比视频。
