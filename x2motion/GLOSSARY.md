# x2motion

x2motion 维护 AgiBot X2 Ultra 的动作数据：把人体动作重定向到 X2，产出离线训练用的片段和实时的参考帧。策略训练与机器人部署不属于本项目。

## 机器人

**X2 Ultra**:
本项目唯一的目标机器人，即铭牌为 "X2 Ultra" 的旗舰版，以 supermimic 训练所用的模型为准，头部两个关节固定，共 29 个可动关节。
_Avoid_: X2、X2 Ultra-N、agibot_x2（它们指代不同版本或代码键名）

**运行限位 (Operating Limits)**:
片段中各关节允许使用的范围：训练模型的关节范围再按实机收窄，只会更窄，不会更宽。
_Avoid_: 关节范围（专指模型文件中的值）、软限位

**X2 任务定义 (X2 Task Definition)**:
重定向时机器人一侧的唯一约定：跟踪哪些机器人连杆、各自的权重、限位、碰撞与缩放。所有人体源共用同一份。
_Avoid_: IK 配置（指某个具体文件）

## 人体侧

**人体源 (Human Source)**:
人体动作的来源：BONES-SEED 动捕数据、MediaPipe 人体检测、PEAR 人体建模。
_Avoid_: 输入格式、数据源

**源适配器 (Source Adapter)**:
把某个人体源的骨架转换为重定向所需的标准人体关键点与朝向的一层，每个人体源一个。
_Avoid_: loader、converter

## 重定向

**重定向后端 (Retarget Backend)**:
把人体动作变成 X2 动作的求解器。目前只有 GMR 一个后端（片段清单的 `backend` 固定为 `gmr`）；soma-retargeter 不作为后端接入（ADR 0002），只借用了它的目标构造（ADR 0006）。
_Avoid_: retargeter（泛指时可用，但指具体实现时用后端名）

## 离线

**离线线 (Offline Line)**:
从人体源数据集批量生成训练集的流程。
_Avoid_: 训练管线、batch pipeline

**片段 (Clip)**:
一段完整的 X2 动作，带有完整的来源记录（人体源、后端、配置）。
_Avoid_: motion、动作文件、重定向动作

**训练集 (Training Set)**:
一批通过质检、带版本号、发布后不再修改的片段，交给训练方使用。
_Avoid_: dataset（BONES-SEED 这类原始数据才叫数据集）

**清单 (Manifest)**:
记录片段与训练集来源、参数和质检结果的账本，纳入版本管理；数据本体不纳入。
_Avoid_: index、metadata

**质检 (QC)**:
对片段做的一组自动度量与人工名单，决定它能否进入训练集。
_Avoid_: 过滤、筛选

## 实时

**实时线 (Real-time Line)**:
从视频画面持续产出 X2 参考帧的流程，以发布的参考帧为终点。
_Avoid_: 跟随、followme、遥操作

**参考帧 (Reference Frame)**:
实时线以固定节拍发出的一帧 X2 动作，字段与片段的单帧相同。
_Avoid_: 目标、指令、command

**实时会话 (Live Session)**:
实时线从启动到停止的一次运行；录制后成为一个片段。
_Avoid_: 录像、stream

**根节点平移 (Root Translation)**:
参考帧中 pelvis 的水平位置 xy：人自实时会话开始以来的水平位移，按根缩放映射到 X2。实时线默认关闭（xy=0）。
_Avoid_: 位移跟随、walk follow
