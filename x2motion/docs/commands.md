# x2u 命令参考

命令格式统一为：

```bash
x2u <模块> <命令> [参数]
```

| 模块 | 作用 | 命令 | 使用环境 |
|---|---|---|---|
| `offline` | 离线数据重定向：BONES-SEED → 片段 → 质检 → 训练集 | `ingest` `run` `report` `build-set` `export` | `.venv`（没有时 `.venv-live`） |
| `video` | 视频重定向：视频文件 → MediaPipe/PEAR → GMR | `retarget` `render` | `.venv-live` |
| `camera` | 摄像头实时重定向，以 50 Hz 输出参考帧 | `retarget` | `.venv-live` |
| `clip` | 片段 npz 文件（训练片段、录制、抽样） | `view` `validate` | `.venv`（没有时 `.venv-live`） |

**查看帮助**：可以逐级查看，例如 `x2u` → `x2u video` → `x2u video retarget -h`。

**安装短命令**：只需要做一次。安装后在任意目录都能用 `x2u`，并且会按模块自动选择环境：

```bash
ln -s "$PWD/tools/x2u" ~/.local/bin/x2u     # 在仓库根目录 <仓库>/arena_show_handoff/x2motion 下执行
```

如果没有安装短命令，可以用完整路径：离线和片段命令用 `.venv/bin/x2u`，视频和摄像头命令用 `.venv-live/bin/x2u`。
`.venv-live` 也能跑离线、片段命令和测试；上一级的 `setup.sh` 只创建 `.venv-live`，没有 `.venv` 时短命令会自动退回
`.venv-live`（在 stderr 提示一次）。环境怎么创建见 [README](../README.md#环境)。

配置文件、manifest 和输出目录都按仓库根目录解析，跟当前所在目录无关。视频这类输入文件的相对路径则相对当前目录。

---

## 一、常用场景

### 1. 第一次从 BONES-SEED 生成训练集

```bash
x2u offline ingest                       # 扫描数据集，生成清单
x2u offline run --workers 8              # 重定向 → 转换 → 质检（有进度条）
x2u offline report                       # 查看通过多少、被拒多少、主要原因
x2u offline build-set --dry-run          # 预览：会打包多少片段
x2u offline build-set                    # 正式发布 → output/sets/bones_gmr-vN/
```

supermimic 训练时读取：`--motion-file <仓库>/arena_show_handoff/x2motion/output/sets/bones_gmr-vN/packed`

### 2. 改了代码或配置后重跑

```bash
x2u offline run                          # 只重算受影响的片段，其余直接命中缓存
x2u offline report
x2u offline build-set                    # 版本号自动 +1，旧版本不会被覆盖
```

每个阶段的缓存键都是哈希，由这些组成，改了代码或配置不用手动清缓存：

| 阶段 | 键的组成 |
|---|---|
| 重定向 | 源文件 sha256 + X2 任务定义与适配器的哈希（`spec_digest`）+ MJCF sha256 + 关节列表（随 `robot.welded_joints` 变）+ 50 fps |
| 转换 | 重定向的键 + `robot.foot_bodies`（对齐地面用） |
| 质检 | 转换的键 + `robot.foot_bodies`（支撑脚指标用） |

每个阶段还要加上它所依赖源码的哈希（文件清单在 `src/x2u/offline/stages.py` 的 `STAGE_CODE`，例如重定向包括
`retarget/task.py`、`limbs.py`、`gmr/`、`sources/bones_seed.py` 和 `LIMB_SEGMENTS`）和一个手动版本号（`RETARGET_VERSION`、
`CONVERT_VERSION`、`qc.QC_VERSION`，只在源码以外的东西变了时才需要改）。编译好的机器人模型 `.cache/robot/*.mjb` 按
MJCF 内容、`robot.welded_joints` 和 MuJoCo 版本区分。2026-12-01 起键里加入了源码哈希，旧缓存会全部失效一次。

源文件被原地替换、但没有重新 `ingest` 时，`run` 会发现它的大小或修改时间和清单不一致，提示
`source changed since ingest, re-hashing` 并重新计算哈希，不会命中旧缓存。
如果要彻底重算，可以删掉 `.cache/`（这个目录可以安全删除）。

### 3. 试跑或调试少量片段

```bash
x2u offline run --limit 20                                       # 只跑前 20 个
x2u offline run --clip Relaxed_stoop_down_003__A057_M            # 只跑指定片段
x2u offline run --clip A --clip B --workers 1                    # 多个片段，单进程（方便看报错）
x2u offline run --limit 20 --collection scratch                  # 结果写到单独的清单，不影响 bones_gmr
```

### 4. 查看质检结果，手动放行或剔除片段

```bash
x2u offline report -v                    # 列出每个被拒片段和具体原因
```

- 质检阈值在 `config/qc.yaml`。
- 强制放行：把片段 ID 写进 `manifests/lists/allow.txt`，每行一个，`#` 后面是注释。
- 强制剔除：写进 `manifests/lists/deny.txt`。deny 的优先级高于 allow。
- 改完之后重新执行 `x2u offline report` 和 `x2u offline build-set` 即可，不需要重跑 `run`。

### 5. 抽样导出片段，逐个查看动作

```bash
x2u offline export                                   # 随机抽 1/3 → output/samples/<名字>/{pass,rejected}/
x2u offline export --fraction 0.1 --seed 1           # 抽 10%，换一个随机种子
x2u clip view output/samples/<名字>/rejected         # 在 MuJoCo 里依次播放被拒的片段
x2u clip view output/samples/<名字> --speed 0.5 --loop
```

导出目录里有 `index.json` 和 `index.csv`，列出每个片段的来源、质检结论和主要指标。

### 6. 把一个视频重定向成机器人动作并录下来

```bash
x2u video retarget dance.mp4 --perception pear --record              # → output/live_sessions/<时间>_pear.npz
x2u video retarget dance.mp4 --perception pear --record --preview    # 边跑边看 3D 预览
x2u clip view output/live_sessions/<时间>_pear.npz                   # 回放录下的片段
```

跟踪中断（丢人）超过 0.5 s 的地方会切开，不跨过中断插值：每段连续跟踪存成一个 npz、在
`manifests/clips/live_sessions.jsonl` 登记一行。只有一段时文件名不变；有多段时依次加后缀 `_s01`、`_s02`…。
结束时打印的汇总里 `recording` 是这些文件路径的列表。

### 7. 生成“源视频 + 重定向机器人”的并排视频

```bash
x2u video render dance.mp4 --perception pear                 # → output/videos/dance_source_pear.mp4（源视频 | 机器人）
x2u video render dance.mp4 --perception pear --root-translation   # 机器人跟着人在地面上移动
x2u video render dance.mp4 --max-frames 300                  # 只处理前 300 帧，快速看效果
x2u video render dance.mp4                                   # 默认两个方案：源视频 | MediaPipe | PEAR
x2u video render dance.mp4 --perception pear --out /tmp/p.mp4 --panel-height 720
```

运行结束后会打印 JSON，包括每个方案的跟踪接受率。给了两个方案时，还会打印两者的关节角差异（均值、p95、差异最大的 5 个关节）。

### 8. 摄像头实时驱动

```bash
x2u camera retarget --preview --show-camera                          # MediaPipe，3D 预览 + 摄像头画面
x2u camera retarget --perception pear --preview --show-camera        # PEAR（需要 CUDA）
x2u camera retarget --index 1 --preview                              # 用 /dev/video1
x2u camera retarget --perception pear --root-translation --preview   # 机器人跟随人在地面上移动
x2u camera retarget --perception pear --record                       # 录下这次会话
```

按 `Ctrl+C` 结束；如果开了 `--show-camera`，也可以在摄像头窗口里按 `q` 结束。摄像头断开（拔插 USB、相机节点重启）不会结束
会话：程序等待并重新打开摄像头，期间每 5 s 打印一行日志。

### 9. 发布到 ROS2

```bash
ros2/build.sh                                                        # 只需要构建一次
source /opt/ros/humble/setup.bash && source ~/.cache/x2u/ros2/install/setup.bash
x2u camera retarget --perception pear --ros2                         # 摄像头 → /x2u/reference_frame
x2u video retarget dance.mp4 --realtime --perception pear --ros2     # 视频按真实帧率模拟摄像头
```

两条 `source` 必须在运行 `x2u` 的同一个终端里执行。消息字段见 [reference_frame 契约](contracts/reference_frame.md)。

### 10. 检查片段文件格式

```bash
x2u clip validate output/live_sessions/*.npz        # 全部通过时退出码为 0，否则为 1
```

### 11. 开发相关（不属于 x2u 命令）

```bash
.venv/bin/python -m pytest -q          # 测试
.venv/bin/ruff check src               # 代码检查
.venv/bin/python tools/gen_retarget_configs.py \
  ~/桌面/motion_redirect/AgibotX2-Retargeter/gmr_x2_overlay/ik_configs ~/桌面/motion_redirect/soma-retargeter
                                       # 重新生成重定向任务定义（ADR 0006）
```

只有 `.venv-live` 时（`setup.sh` 只创建它），把 `.venv/bin/` 换成 `.venv-live/bin/`，结果相同。

---

## 二、参数参考

“默认”一栏写“—”，表示不加这个参数就不启用；这一栏为空，表示它是位置参数（必填）。

### `x2u offline ingest`

扫描人体动作数据集，生成 `manifests/sources/<source>.jsonl`。大小和修改时间都没变的文件会被跳过，不会重新计算哈希。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--source` | `bones_seed` | 数据集名称（目前只有 `bones_seed`，路径在 `config/paths.yaml` 的 `datasets` 下配置） |

### `x2u offline run`

逐个片段执行：重定向 → 转换（裁剪到关节限位、对齐地面）→ 质检。中间结果缓存在 `.cache/`（缓存键见场景 2），结果合并写入
`manifests/clips/<collection>.jsonl`。如果清单还不存在，会先自动执行一次 `ingest`。

清单至少每 30 s 写一次，结束时也会写，按 `Ctrl+C` 中断时已完成的片段同样会保存（退出码 130）。某个工作进程崩溃
（段错误、被 OOM 杀掉）时，当时正在处理的片段记为失败（`worker crashed ...`），换一个新进程池继续处理其余片段；
重新执行 `run` 即可重试这些片段，其余片段直接命中缓存。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--source` | `bones_seed` | 数据集名称 |
| `--collection` | `bones_gmr` | 结果清单的名字；用别的名字可以和正式清单分开 |
| `--limit N` | — | 只处理前 N 个片段，N 至少为 1 |
| `--clip ID` | — | 只处理这个片段 ID，可以写多次；ID 不在数据集清单里时报错并列出这些 ID |
| `--workers N` | min(8, CPU核数−1) | 并行进程数，至少为 1，每个约占 1 GB 内存；设为 `1` 时单进程运行，方便调试 |

### `x2u offline report`

按 `config/qc.yaml` 的阈值和 allow/deny 名单，统计通过和被拒的片段数，并按原因分类计数。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--collection` | `bones_gmr` | 要统计的清单 |
| `-v`, `--verbose` | — | 额外列出每个被拒片段和它的全部原因 |

### `x2u offline build-set`

把通过质检的片段打包成带版本号的训练集，输出到 `output/sets/<name>-vN/{packed/, manifest.json}`。
这些文件是只读的。清单副本保存在 `manifests/sets/<name>-vN.json`（进 git）。

- 版本号 N 取 `output/sets/` 和 `manifests/sets/` 里同名训练集的最大版本号再加 1，所以换了 `X2U_OUTPUT_ROOT`
  或在新克隆里 `output/` 为空时，也不会重新发出已进 git 的版本。版本目录和已入库的清单副本都不会被重复使用或覆盖，
  目标已存在时直接报错。
- 写任何文件之前先加载并校验每个入选片段的 npz；有文件缺失或损坏时报错并列出这些片段（`--dry-run` 也一样），
  什么都不写，版本号也不会被占用。打包先写到 `output/sets/` 下的隐藏临时目录，全部完成后再改名为 `<name>-vN/`，
  中途失败不会留下半成品。
- 入选片段由别的机器人模型生成时报错；由旧的 X2 任务定义生成（`spec_digest` 与当前不同）时也报错，并按
  `spec_digest` 列出片段数。重新 `run` 即可，确实要打包时加 `--allow-stale`。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--name` | `bones_gmr` | 训练集名称，版本号 N 在同名训练集里自动递增 |
| `--collection` | `bones_gmr` | 从哪个清单取片段 |
| `--dry-run` | — | 只统计和检查（包括片段文件），不写文件，用来预览 |
| `--allow-stale` | — | 允许打包用旧任务定义生成的片段（会打印警告，`manifest.json` 的 `spec_digests` 里能看到不止一个） |

### `x2u offline export`

从清单里随机抽取一部分片段，按质检结论复制到 `output/samples/<name>/{pass,rejected}/`，并附带 `index.json` 和 `index.csv`。
这是用来人工查看的，不是训练集。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--collection` | `bones_gmr` | 从哪个清单抽样 |
| `--fraction` | `1/3` | 抽样比例，取值范围 (0, 1] |
| `--seed` | `0` | 随机种子；种子相同，抽到的片段也相同 |
| `--name` | `<collection>-<日期>-<百分比>pct-seed<N>` | 输出目录名；目录已存在时会报错，不会混入两次导出 |

### `x2u video retarget <视频>`

用实时管线处理一个视频文件，以 50 Hz 产生参考帧，并显示按帧计算的进度条。默认按视频时间逐帧处理，不丢帧，结果可以复现。
结束时打印汇总：帧数、接受帧数、IK 耗时等。

| 参数 | 默认 | 作用 |
|---|---|---|
| `<视频>` | | 输入视频文件路径 |
| `--perception` | `mediapipe` | 动捕方案：`mediapipe`（快，CPU 即可）或 `pear`（3D 更准，需要 CUDA） |
| `--record` | — | 把这次会话保存成 50 fps 片段，输出到 `output/live_sessions/<时间>_<方案>.npz`，并登记到 `manifests/clips/live_sessions.jsonl`。跟踪中断超过 0.5 s 处切开，每段一个文件、一行清单，多段时文件名加 `_s01`、`_s02`…（见场景 6） |
| `--ros2` | — | 发布到 ROS2 话题 `/x2u/reference_frame`（需要先 source，见场景 9） |
| `--preview` | — | 打开 MuJoCo 3D 预览：0.5 m 棋盘格地面，相机跟随骨盆，地面上画出最近 5 s 的根轨迹 |
| `--show-camera` | — | 显示输入画面窗口，标出跟踪状态（PEAR 还会画出人体框），按 `q` 退出 |
| `--realtime` | — | 按视频原始帧率播放、使用墙钟时间戳，模拟摄像头；处理跟不上时会丢帧 |
| 以及下面的[通用跟踪参数](#通用跟踪参数)，`--heading` 默认是 `start` | | |

### `x2u video render <视频>`

把视频重定向到机器人，再渲染成并排的 mp4：`源视频 | 机器人`，每个 `--perception` 方案一个机器人面板。
每个方案各跑一遍完整视频，所有机器人面板用同一个相机视角，逐帧对齐。
面板标题显示该帧是“tracking”还是“lost”，以及全片的接受率。如果装了 ffmpeg，会转码成 H.264，浏览器和聊天软件都能直接播放。

| 参数 | 默认 | 作用 |
|---|---|---|
| `<视频>` | | 输入视频文件路径 |
| `--perception` | `mediapipe pear` | 动捕方案，可以写一个或两个，每个对应一个机器人面板，顺序就是从左到右的顺序 |
| `--out` | `output/videos/<视频名>_source_<方案>.mp4` | 输出文件路径 |
| `--panel-height` | `960` | 输出视频高度（像素），调小可以加快渲染、减小文件 |
| 以及下面的[通用跟踪参数](#通用跟踪参数)，`--heading` 默认是 `camera` | | |

### `x2u camera retarget`

从摄像头实时重定向，用墙钟时间以 50 Hz 输出参考帧。按 `Ctrl+C` 结束；摄像头输入没有终点，所以不显示进度条。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--index N` | `0` | 摄像头编号，对应 `/dev/videoN` |
| `--perception` | `mediapipe` | 同 `video retarget` |
| `--record` | — | 同 `video retarget` |
| `--ros2` | — | 同 `video retarget` |
| `--preview` | — | 同 `video retarget` |
| `--show-camera` | — | 显示摄像头画面，按 `q` 退出 |
| 以及下面的[通用跟踪参数](#通用跟踪参数)，`--heading` 默认是 `start` | | |

### 通用跟踪参数

`video retarget`、`video render` 和 `camera retarget` 都支持以下参数。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--root-translation` | —（机器人原地，根节点 xy = 0） | 让机器人跟随人的水平移动。深度的绝对尺度取决于 `--camera-hfov-deg` 是否准确 |
| `--heading start\|camera` | 见各命令 | 朝向基准。`start`：以第一个姿态的朝向为零；`camera`：人面向镜头时，机器人朝向正前方（面向观众） |
| `--camera-calib off\|auto\|PATH` | `video retarget`、`video render` 为 `off`；`camera retarget` 为 `auto` | 现场相机标定（`x2u-calib` 生成）。`off`：不用标定，按下面两个参数假设相机；`auto`：有 `calibration/camera/camera.yaml` 就用它，没有就同 `off`；`PATH`：用这个文件（必须存在）。用了标定时，下面两个参数被忽略 |
| `--camera-pitch-deg` | `0` | 相机向下倾斜的角度（度），用来把画面里的人校正为直立；没有标定时才生效 |
| `--camera-hfov-deg` | `70` | 相机水平视场角（度），决定深度和水平位移的尺度；换了摄像头应该填它的实际值；没有标定时才生效 |
| `--smoothing auto\|on\|off` | `auto` | 关键点低通滤波。`auto` 时只对 PEAR 开启（MediaPipe 自带平滑），会带来约 17 ms 延迟 |
| `--max-frames N` | — | 处理 N 帧后停止 |
| `--allow-cpu` | — | 没有 CUDA 时允许 PEAR 用 CPU 运行（非常慢，只适合调试） |

### `x2u clip view <路径...>`

在 MuJoCo 里依次播放片段，场景和 `--preview` 相同：地面网格加根轨迹。路径可以是 npz 文件，也可以是目录（会递归查找 `*.npz`）。
关闭窗口即可结束。

| 参数 | 默认 | 作用 |
|---|---|---|
| `<路径...>` | | 一个或多个 npz 文件或目录 |
| `--speed` | `1.0` | 播放倍速，例如 `0.5` 是慢放 |
| `--loop` | — | 播完最后一个后从头开始 |

### `x2u clip validate <路径...>`

按 [clip_npz 契约](contracts/clip_npz.md) 检查片段文件，最后打印 `{"checked": N, "failed": M}`。有失败时退出码为 1，可以在脚本里使用。

| 参数 | 默认 | 作用 |
|---|---|---|
| `<路径...>` | | 一个或多个 npz 文件 |

---

## 三、输出位置

| 位置 | 内容 | 由哪个命令产生 |
|---|---|---|
| `manifests/sources/<source>.jsonl` | 数据集清单 | `offline ingest` |
| `manifests/clips/<collection>.jsonl` | 每个片段的处理状态和质检指标 | `offline run` |
| `manifests/clips/live_sessions.jsonl` | 录制会话的清单 | `video` / `camera retarget --record` |
| `manifests/sets/<name>-vN.json` | 训练集清单副本（进 git） | `offline build-set` |
| `.cache/{retarget,convert,qc}/` | 中间结果缓存，可以删除 | `offline run` |
| `.cache/robot/*.mjb` | 编译好的机器人碰撞模型缓存，可以删除 | 第一次加载机器人模型的任何命令 |
| `output/sets/<name>-vN/` | 训练集（只读） | `offline build-set` |
| `output/samples/<name>/` | 抽样导出 | `offline export` |
| `output/live_sessions/*.npz` | 录制的片段（`<时间>_<方案>.npz`，多段时 `<时间>_<方案>_s01.npz`…） | `video` / `camera retarget --record` |
| `output/videos/*.mp4` | 源视频 + 机器人并排视频 | `video render` |

## 四、环境变量与配置

| 名称 | 作用 |
|---|---|
| `X2U_VENV=.venv-live` | 强制 `x2u` 短命令使用指定的环境（相对仓库根目录，或绝对路径） |
| `X2U_<KEY>` | 覆盖 `config/paths.yaml` 里的路径，例如 `X2U_OUTPUT_ROOT`、`X2U_ROBOT__MJCF`（双下划线表示层级） |
| `config/local.yaml` | 本机的路径覆盖（不入库） |
| `config/qc.yaml` | 质检阈值 |
| `manifests/lists/{allow,deny}.txt` | 质检的放行名单和剔除名单 |

### 现场标定

现场标定单独放在 `calibration/`（2026-12-01 从 `config/` 移过来），由 `x2u-calib` 写入：

| 位置 | 内容 |
|---|---|
| `calibration/camera/` | 相机标定 `camera.yaml`（`--camera-calib auto` 读它）、内参 `intrinsics.yaml`、身高 `person_*.yaml` |
| `calibration/actor_zone/` | 站位区 `actor_zone.yaml`、参数 `actor_tuning.yaml` |

`x2u-calib` 覆盖旧文件前留下的备份 `*.yaml.bak-*` 不入库。
