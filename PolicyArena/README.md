# Policy Arena

把训练好的跟踪策略、机器人模型和参考动作放进同一个 MuJoCo 场景：看策略跟得怎么样，比较几个策略，或者换一批动作再试。

![两个策略并排跟踪同一段动作](docs/view-web.webp)

| 命令 | 做什么 | 需要策略 |
|---|---|---|
| `arena view` | 看策略跟踪参考动作，可以多个策略并排 | 是 |
| `arena eval` | 对一批动作批量评估，输出对比表 | 是 |
| `arena replay` | 只摆出参考动作，检查关节限位、穿地、自碰撞 | 否 |
| `arena show` | 摄像头实时重定向，策略在仿真里跟踪 | 是 |
| `arena play` | 「墙来了」小游戏，建立在 `show` 之上 | 是 |
| `arena info` / `arena snapshot` | 打印策略和机器人的接口 / 离屏截图 | 是 |

策略直接给 SuperMimic 导出的 `.onnx` 文件，关节顺序、默认姿态、action scale 和观测布局由 `robot.yaml` 与模型的输入维度推出来。机器人可以是任意带浮动基座的 MJCF。参考动作支持 npz、GMR 的 pkl 和 csv，帧率不同时自动重采样。

## 安装

```bash
cd PolicyArena
uv sync                      # mujoco, onnxruntime, viser
uv sync --extra torch        # 用到 TorchScript 策略或依赖 torch 的插件时
```

pypi.org 连不上时：`UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ uv sync`。

全部命令和参数见 [docs/commands.md](docs/commands.md)。

## 策略诊断 `arena view`

```bash
# 两个策略并排，原生窗口
uv run arena view \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k \
            assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test

# 浏览器页面
uv run arena view --ui web \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz

# 同一个策略跑在更重的机器人上
uv run arena view --policy "assets/agibot-x2-ultra/policies/x2_gencoord_13k@:heavy" \
  --motions assets/agibot-x2-ultra/motions/test
```

![原生窗口里并排的两个策略，半透明的是各自的参考动作](docs/side.webp)

每个策略有自己独立的物理世界，机器人之间不会相撞。原生窗口右上角的表列出最近 1 秒的奖励、整段平均、归一化回报和身体位置误差。

| 按键 | 作用 | 按键 | 作用 |
|---|---|---|---|
| ← / → | 上一个 / 下一个片段 | PgUp / PgDn | 上一个 / 下一个动作目录 |
| 空格 | 暂停 / 继续 | ↓ | 暂停时单步 |
| Enter | 从头播放当前片段 | - / = | 减速 / 加速 |
| Home | 相机跟随开关 | End | 片段结束后：循环 → 下一个 → 停止 |
| P | 奖励曲线 | V | 显示 / 隐藏参考动作 |
| O | 并排 / 重叠 | Tab | MuJoCo 自带的面板 |

浏览器页面分三栏：左边是片段库，中间是场景，右边是所选策略的诊断。场景下方的抽屉里有曲线、关节、运行记录和事件四页。页面右上角的「+」可以在运行时添加策略和参考动作。快捷键按 `?` 查看。

## 批量评估 `arena eval`

```bash
uv run arena eval \
  --policy assets/agibot-x2-ultra/policies/x2_gencoord_12k assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test --workers 2 --reset-on-fall --out cmp.csv

uv run arena info --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --robot assets/agibot-x2-ultra --motions assets/agibot-x2-ultra/motions/test

uv run arena snapshot --policy assets/agibot-x2-ultra/policies/x2_gencoord_13k \
  --motions assets/agibot-x2-ultra/motions/test --at 2 5 --out shot.png      # 无显示器时加 MUJOCO_GL=egl
```

`eval` 的输出是每个策略在每段动作上的奖励、归一化回报、身体误差和是否跌倒。同时开的进程不要太多，X2 Ultra 上建议 `--workers 2`。

## 动作回放 `arena replay`

`replay` 不加载策略，只把参考动作逐帧摆到机器人上，用来检查重定向的结果。

![动作回放页面](docs/replay-web.webp)

```bash
uv run arena replay --motions assets/agibot-x2-ultra/motions/test       # 自动使用上一级目录的 robot.yaml
uv run arena replay --robot assets/agibot-x2-ultra path/to/other.xml --motions my_clips/
uv run arena replay --ui web --motions assets/agibot-x2-ultra/motions/test --fps 50
```

加载片段时会检查每一帧，给出三项结果：

- 超出关节限位的关节数和角度；
- 机器人穿入地面的深度；
- 发生自碰撞的几何体对数。

浏览器页面在时间轴上用三种颜色标出有问题的区间，下方抽屉的「检查时间线」按机器人逐项列出，「关节」页显示每个关节的位置、上下限和离限位的距离。快捷键：空格播放，`[` `]` 切换片段，`,` `.` 逐帧，`N` / `Shift+N` 跳到下一处 / 上一处问题。

## 实时演示 `arena show`

摄像头或视频经过 x2motion 实时重定向成 50 Hz 的参考帧，策略在 MuJoCo 里跟踪。

![实时演示页面](docs/show.webp)

```bash
uv run arena show                                              # ROS2 相机、PEAR、站位触发，http://localhost:8080
uv run arena show --source webcam:0 --perception mediapipe --trigger auto
uv run arena show --source "video:$HOME/下载/dance.mp4" --trigger auto
uv run arena show --source replay:assets/agibot-x2-ultra/motions/test/jog_backward_loop_001__A040_M.npz --trigger auto
```

页面左边是摄像头画面、输入源和姿态估计的选择，中间是机器人和蓝色的参考动作，右边是策略状态。空格开始或暂停，`S` 开始或结束一轮，`C` 回到中心，`V` 回正视角，`M` 全屏。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source` | `ros` | `ros[:TOPIC]`、`webcam:N`、`video:PATH`、`replay:NPZ` |
| `--perception` | `pear` | `pear`（GPU）或 `mediapipe`（CPU） |
| `--policy` | `x2_gencoord_13k` | 跟踪策略 |
| `--trigger` | `zone` | `zone` 人走进站位区开始，`button` 用页面按钮，`auto` 看到人就跟随 |
| `--lookahead` | 11 帧 | 机器人比参考晚多少帧开始动。0 表示用策略的整个窗口（SuperMimic 是 46 帧） |
| `--root-translation` | 关 | 人走动时机器人跟着走。单目深度噪声大，默认关闭 |
| `--host` / `--port` | `127.0.0.1` / `8080` | 局域网访问时用 `--host 0.0.0.0` |

`--trigger zone` 需要事先做好[站位标定](../x2motion/README.md#标定)。

### 控制面板

![控制面板](docs/show-config.webp)

页面顶栏的控制面板按管线阶段分组：视角校正、运动稳定、时延与平滑、演出流程与安全、画面与记录。选中一项后，右侧说明它的作用，以及修改后是立即生效还是要重启 x2motion 子进程。需要重启的修改先暂存，点「应用并重启」一起生效；「保存为默认」把设置写进 `config/live.yaml`。所有配置项的定义在 `show/livecfg.py`。

### 运行方式

- **x2motion 子进程**：默认用 `../x2motion/.venv-live/bin/python` 启动 `show/bridge.py`，可以用 `$X2U_PYTHON` 或 `--x2u-python` 改。参考帧走一个 socket，摄像头预览图走另一个，网络拥塞时只保留最新的一帧。
- **入场**：人走进站位区（或点播放栏）后开始一轮，以人当时的朝向为前方，用约 0.5 秒过渡到实时参考。
- **丢人和跌倒**：看不到人超过 1 秒回到站姿；跌倒后停一下，再从站姿重新入场。
- **对称推理**（默认开）：每一步把镜像后的观测也送进策略，两个动作取平均。SuperMimic 训练时没有对称约束，这样能消掉策略自身的左右偏向。
- **跟随走动**（默认关）：人走开时，机器人用生成的步子跟过去。策略本身看不到参考的位置，只靠跟踪参考走不出人的距离。
- **运行时切换**：左栏可以换摄像头、换视频、换姿态估计模型；右栏可以换策略。新策略在后台加载，换上后机器人重新入场。

## 墙来了 `arena play`

`play` 复用 `show` 的实时跟踪，加了一堵从正面过来的墙。墙上有一个空隙，形状是机器人的某个姿势。墙碰到机器人的那一刻判定得分：

得分 = 100 ×（1 − 撞墙面积 ÷ 机器人轮廓面积），空隙边缘 2 cm 以内不算撞。

| 分数 | 结果 |
|---|---|
| 90 及以上 | 完美，3 颗星 |
| 80–89 | 很好，2 颗星 |
| 75–79 | 通过，1 颗星 |
| 75 以下 | 撞墙。机器人有四分之一以上在空隙外时，墙被撞碎，机器人被撞飞 |

擦到墙但没到撞碎的程度时，墙被撞掉一块继续前进，机器人被推得后退几步。

![穿过空隙](docs/play-game.webp)

```bash
uv run arena play                                              # ROS2 相机、PEAR
uv run arena play --source webcam:0 --perception mediapipe
uv run arena play --source replay:assets/agibot-x2-ultra/motions/test/dance_hiphop_james_brown_R_002__A313_M.npz
```

### 游玩

一局有 1 到 20 面墙，从 8 米外以 0.8、1.2 或 1.8 m/s 的速度过来。「匹配」模式随机抽取空隙，或者指定一个；「排位」模式固定打一组关卡，填上名字后成绩进入排行榜。

![选择关卡](docs/play-setup.webp)

右上角的「你的轮廓」显示空隙和机器人当前的轮廓，红色是会撞到墙的部分。每面墙过后机器人回到中心，重新跟上人再来下一面。

### 热身

「跟我动」页面没有墙，机器人跟着你做一个回合，时长和 `show` 共用。打开「站定开始」后，人在站位区站稳 1.5 秒自动开始，这需要 PEAR 和站位标定。

![热身](docs/play-warm.webp)

### 采集

摆好姿势后开始采集，最长 60 秒。停止后用时间轴回看，选中的帧会变成新的空隙，可以设置难度和边缘的膨胀量（0–20 cm，默认 5 cm）。空隙由仿真里机器人的实际姿态生成，所以一定是机器人做得到的姿势。

![采集](docs/play-capture.webp)

### 空隙库和快捷键

空隙库在 `play_holes/` 下，按 `easy`、`normal`、`hard` 分成三个目录。每个空隙是一对文件：`NAME.npz` 保存空隙、轮廓和机器人姿态，`NAME.png` 是墙面图。可以在页面上改难度或删除，手动增删文件后点「刷新」。

| 按键 | 作用 | 按键 | 作用 |
|---|---|---|---|
| 空格 | 暂停 / 恢复画面 | Enter | 底部的主按钮 |
| 1 / 2 / 3 | 热身 / 游玩 / 采集 | P | 收起 / 展开面板 |
| G / F | 参考动作 / 相机跟随 | C | 回到中心 |
| V | 视角复位 | M | 全屏 |
| ← / → | 采集回看时逐帧 | A | 选中 / 取消当前帧 |

网址后加 `#mocap` 直接打开热身，加 `#capture` 直接打开采集。

## AgiBot X2 Ultra

`assets/agibot-x2-ultra/` 是 x2motion 重定向和 SuperMimic 训练所用的同一个模型：29 个关节，头部的两个关节焊死。

```text
assets/agibot-x2-ultra/
  robot.yaml
  scene.xml
  assets/                 网格
  policies/
    x2_gencoord_12k/      两个 SuperMimic 检查点
    x2_gencoord_13k/
  motions/test/           5 段测试动作，取自 x2motion 的训练集 bones_gmr-v1
```

`scene.xml` 由 SuperMimic 的 `scripts/export_arena_robot.py` 从训练场景导出，执行器增益和仿真参数与训练时一致。`robot.yaml` 的 `source.sha256` 记录了源模型的哈希，`tests/test_x2_ultra.py` 会检查三处模型是否一致。

模型或训练任务有变化时重新导出：

```bash
cd supermimic_ws/supermimic
uv run src/supermimic/scripts/export_arena_robot.py \
  --motion-file <仓库>/x2motion/output/sets/bones_gmr-v1/packed --out <仓库>/PolicyArena/assets/agibot-x2-ultra
```

策略只需要 `actor.pt`：

```bash
supermimic_ws/supermimic/.venv/bin/python -I tools/export_supermimic_x2.py RUN_DIR/actor.pt \
  --out assets/agibot-x2-ultra/policies/NAME --note "说明"
```

## 配置

### `robot.yaml`

机器人目录下的 `robot.yaml` 描述模型和默认接口。只有 `mjcf` 是必填的，其余都可以推断。

```yaml
name: agibot_x2_ultra
mjcf: scene.xml
root_body: pelvis               # 带自由关节的 body
anchor_body: pelvis             # 锚点观测和指标参考的 body
tracked_bodies: [pelvis, ...]   # 计算指标用的 body
default_joint_pos: {".*_knee_joint": 0.3}   # 正则对应的值，或按关节顺序的列表
soft_joint_limit_factor: 0.9    # 复位时关节角限制在关节范围的这个比例内
add_floor: auto                 # MJCF 没有地面时补一个
name_prefix: ""                 # MJCF 里名字的前缀

policy:                         # 这个机器人上所有策略的默认接口
  control_dt: 0.02
  layout: supermimic            # 策略没写 inputs 时如何组织观测
  action: {scale: auto, offset: default, control: position}
metrics:
  fall_height: 0.25             # 根高度与参考相差超过它算跌倒
  fall_tilt: 0.8                # 或重力投影的 z 分量相差超过它
variants:                       # 物理变体：机器人路径:VARIANT 或 策略路径@:VARIANT
  heavy: {mass_scale: 1.2}
  slippery: {friction_scale: 0.5}
  weak_knees: {actuator_kp: {".*_knee_joint": 60}, actuator_kd: 2.0}
```

变体只改变被仿真的机器人，策略仍然按它训练时的接口运行，所以 `策略@:heavy` 表示同一个控制器跑在更重的身体上。

### 策略接口

策略可以是一个模型文件（`.onnx`、TorchScript 的 `.pt`）、一个 yaml，或者一个包含 `policy.yaml` 的目录。接口按下面的顺序补齐，后面的覆盖前面的：

1. 内置默认值；
2. 机器人 `robot.yaml` 的 `policy:` 段；
3. 策略自己的 yaml。

| 项 | 没写时 |
|---|---|
| `joint_names` | 机器人 MJCF 的关节顺序 |
| `default_joint_pos` | 机器人的默认姿态 |
| `action.scale` | `0.25 × 力矩上限 ÷ kp`，从 MJCF 的执行器读出 |
| `inputs` | 由 `layout` 根据模型的输入维度推出 |

策略 yaml 里可以写的全部项目见 `src/policy_arena/policy.py` 开头的说明。观测项的定义在 `src/policy_arena/obs.py`，可以用 `register_term` 添加新的项，用 `policy.register_layout` 添加新的布局。

`format: plugin` 可以用 Python 类包装策略：类签名 `Class(spec, robot, **plugin_args)`，实现 `act(inputs, agent)` 返回原始动作。

### 参考动作

| 格式 | 需要的字段 |
|---|---|
| npz（SuperMimic / BeyondMimic） | `fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w` |
| npz（通用） | `fps, root_pos, root_quat, joint_pos` |
| npz（x2motion 片段） | `fps, root_pos_w, root_quat_w, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w, joint_names` |
| pkl（GMR） | `fps, root_pos, root_rot, dof_pos`。pickle 会执行代码，只加载自己的文件 |
| csv | 每行 `x y z qx qy qz qw q1..qJ`，30 fps |

文件里有 `joint_names` 时按名字对应到机器人关节，没有时按关节顺序。

### 接入新机器人

用 SuperMimic 训练好新机器人后，满足下面几条，策略就只需要一个 `.onnx` 文件：

1. `scene.xml` 从训练场景导出，仿真参数、执行器增益和力矩上限与训练时一致；
2. MJCF 里的关节顺序就是训练时的顺序；
3. 默认姿态写在 keyframe 或 `robot.yaml` 的 `default_joint_pos` 里；
4. `robot.yaml` 写了 `policy.control_dt`、`anchor_body`、`tracked_bodies` 和跌倒阈值；
5. 参考动作已经重定向到这个机器人。

哪一条不满足，就在 `robot.yaml` 的 `policy:` 段或策略的 yaml 里显式写出对应项。

## 和训练环境的一致性

`SuperMimic/scripts/check_arena_parity.py` 用同一个检查点比较 PolicyArena（MuJoCo C）和 mjlab（MuJoCo Warp）：从同一状态出发执行同一动作，一个控制步后关节角相差在 1e-7 rad 量级，观测逐项一致，闭环的奖励也一致。

## 代码结构

```text
src/policy_arena/
  core/            与策略无关的共享部分
    robot.py       MJCF 和 robot.yaml → 物理模型、关节映射、变体
    motion.py      读取动作文件、重采样
    reference.py   参考动作映射到机器人；LiveRefTrack 是边跟踪边增长的实时参考
    stage.py       Stage：并排的机器人、动作目录、片段切换、共享时钟
    diagnostics.py 接触统计、关节范围、穿地和自碰撞检查
    ui/            原生窗口、Viser 场景、网页运行时、HTTP 服务、样式和前端
  policy.py        策略文件、默认值合并、观测布局、ONNX / TorchScript / 插件后端
  agent.py         一个机器人加一个策略：复位、控制步
  metrics.py       跟踪奖励、归一化回报、误差、跌倒
  arena.py         Arena(Stage)：加载策略、处理跌倒、记录回合
  replay/          动作回放，只依赖 core
  show/            实时演示：bridge.py 在 x2motion 的环境里运行，session.py 处理实时参考
  play/            墙来了：轮廓、空隙库、游戏逻辑、墙的显示
  cli.py           arena 命令
```

`policy_arena.robot`、`motion`、`reference`、`math_utils` 是指向 `policy_arena.core.*` 的别名，旧脚本可以继续使用。

## 测试

```bash
uv run pytest -q                         # 单元测试，用内置的小机器人
node tests/web_client.test.cjs           # 浏览器页面的交互测试，需要 jsdom@26
node tests/replay_client.test.cjs
node tests/show_client.test.cjs
uv run python tests/native_smoke.py      # 打开原生窗口几秒钟，需要显示器
```

## 已知限制

- 只支持浮动基座的机器人，地形只有平地。
- 原生窗口不能在运行时导入策略和动作，需要用浏览器页面，或者重新启动。
- 窗口不可见时（锁屏、最小化），原生窗口里的叠加面板会停住，仿真不受影响。
