"""The live pipeline's settings shared by ``arena show`` and ``arena play``: one schema, one file.

Every item of the page's control panel is described here once: its group (what problem it addresses), the pipeline
stage it acts in (camera -> mocap -> retarget -> reference shaping -> policy), how a change takes effect (``live``: at
once; ``bridge``: the retargeting process restarts, a few seconds, PEAR reloads its weights), its range, and the
texts the page shows (what it does, what a change does). The page reads the schema with the ``config`` command
(``show/web.py``).

``config/live.yaml`` (next to PolicyArena's ``pyproject.toml``) holds the saved defaults: both programs start from
it, command-line options override it for one run, and the page's save button writes it. A missing file means the
built-in defaults below; an unknown key or a bad value is ignored with a warning (the default is used).

Values are in the ``arena show`` command line's terms (``Show`` fields); ``bridge_kwargs`` / ``show_kwargs`` map
them onto ``BridgeOptions`` (x2motion's process) and ``ShowCfg`` (the session).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # PolicyArena
CONFIG_PATH = ROOT / "config" / "live.yaml"
VERSION = 1

# The pipeline the page draws, in order: (key, zh, en, zh summary, en summary).
STAGES = (
    ("camera", "摄像头", "Camera", "采集画面", "captures the image"),
    ("mocap", "动捕", "Mocap", "从画面估计人体姿态", "estimates the person's pose"),
    ("retarget", "重定向", "Retarget", "人体姿态换成机器人关节", "turns the pose into robot joints"),
    ("shaping", "参考整形", "Shaping", "进策略前修正参考", "corrects the reference"),
    ("policy", "策略", "Policy", "跟踪参考，控制机器人", "tracks it, drives the robot"),
)
# (key, zh, en, zh summary, en summary, subgroups [(key, zh, en)])
GROUPS = (
    ("view", "视角校正", "View correction", "把相机看到的人摆正到真实世界：相机姿态、重力方向、地面和朝向。",
     "Put the person the camera sees upright in the world: camera pose, gravity, floor and heading.", ()),
    ("motion", "运动稳定", "Motion", "让机器人站得稳、少迈小碎步，同时把踢腿这类动作做出来。",
     "Keep the robot standing without small steps, and still let kicks through.",
     (("stand", "站稳", "Standing"), ("action", "动作还原", "Moves"))),
    ("latency", "时延与平滑", "Latency & smoothing", "稳定和跟手之间的取舍：等得越多越平稳，延迟也越大。",
     "Steadiness against responsiveness: waiting for more frames is smoother and later.", ()),
    ("flow", "演出流程与安全", "Show flow & safety", "什么时候开始跟随，人丢了或机器人倒了怎么办。",
     "When following starts, and what happens when the person is lost or the robot falls.", ()),
)
APPLY = {"live": ("立即生效", "Takes effect at once"),
         "bridge": ("需要重启重定向进程（约 5–20 秒，PEAR 要重新加载模型）",
                    "Restarts the retargeting process (5-20 s; PEAR reloads its weights)")}


def T(zh: str, en: str) -> dict:
    return {"zh": zh, "en": en}


@dataclass
class Item:
    key: str
    group: str
    stage: str
    kind: str  # bool | choice | number
    default: object
    apply: str  # live | bridge
    label: dict
    intro: dict
    effects: dict = field(default_factory=dict)  # bool: on/off; choice: per value; number: up/down (zero)
    choices: tuple = ()  # choice: ((value, zh, en), ...)
    min: float = 0.0
    max: float = 1.0
    step: float = 1.0
    unit: str = ""
    scale: float = 1.0  # shown value = value * scale (m -> cm)
    zero: dict | None = None  # the label of 0 (off / auto / full)
    sub: str = ""
    scope: str = "all"  # all | show (arena play keeps its own)
    panel: bool = True

    def check(self, value):
        """The value coerced to the item's type; ValueError when it is not one."""
        if self.kind == "bool":
            if type(value) is not bool:
                raise ValueError(f"{self.key} must be true or false")
            return value
        if self.kind == "choice":
            values = [c[0] for c in self.choices]
            if type(value) is bool:  # YAML 1.1 reads an unquoted off / on as false / true
                value = "on" if value else "off"
            if value in values:
                return values[values.index(value)]
            if self.key == "camera_calib" and isinstance(value, str) and value and Path(value).expanduser().is_file():
                return value  # a calibration file of the command line
            raise ValueError(f"{self.key} must be one of {', '.join(map(str, values))}")
        if type(value) is bool or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{self.key} must be a number")
        if not self.min - 1e-9 <= value <= self.max + 1e-9:
            raise ValueError(f"{self.key} must be within {self.min:g}..{self.max:g}")
        if self.step == int(self.step) and self.min == int(self.min):
            return round(value)
        return round(float(value), 6)

    def schema(self) -> dict:
        out = {k: getattr(self, k) for k in ("key", "group", "sub", "stage", "kind", "default", "apply", "label",
                                              "intro", "effects", "unit", "scale", "zero", "scope")}
        if self.kind == "choice":
            out["choices"] = [{"value": v, "label": T(zh, en)} for v, zh, en in self.choices]
        if self.kind == "number":
            out.update(min=self.min, max=self.max, step=self.step)
        return out


def onoff(on_zh, on_en, off_zh, off_en) -> dict:
    return {"on": T(on_zh, on_en), "off": T(off_zh, off_en)}


def updown(up_zh, up_en, down_zh, down_en, zero_zh=None, zero_en=None) -> dict:
    out = {"up": T(up_zh, up_en), "down": T(down_zh, down_en)}
    if zero_zh:
        out["zero"] = T(zero_zh, zero_en)
    return out


ITEMS = (
    # ------------------------------------------------------------------------------------------------ view correction
    Item("camera_calib", "view", "camera", "choice", "auto", "bridge", T("相机标定", "Camera calibration"),
         T("用现场标定文件（x2motion/calibration/camera/camera.yaml）把画面换算到真实世界：重力方向、地面、焦距和畸变。"
           "只对现场摄像头生效，播放视频文件时不加载。",
           "Uses the site's calibration (x2motion/calibration/camera/camera.yaml) to put the image in the world: gravity, "
           "floor, focal length and distortion. Live cameras only; video files are never calibrated."),
         {"auto": T("加载标定：人被摆正，PEAR 对偏离画面中心的人产生的倾斜也会被修正；有标定时重力校准自动关闭。",
                    "Calibrated: the person stands upright and PEAR's lean towards the image centre is undone; "
                    "gravity levelling turns itself off."),
          "off": T("不用标定：按假设的 70° 视场、水平相机计算，人会随相机俯仰前倾，只能靠重力校准补偿。",
                   "Uncalibrated: an assumed 70 deg level camera; the person leans with the camera's tilt and only "
                   "gravity levelling makes up for it.")},
         choices=(("auto", "自动", "Auto"), ("off", "关闭", "Off"))),
    Item("level", "view", "mocap", "choice", "auto", "bridge", T("重力校准", "Gravity levelling"),
         T("人开场站定时，把整个姿态转到机器人质心落在双脚上方，补偿相机俯仰和 PEAR 自身的前倾。",
           "When the person first stands still, the whole pose is turned until the robot's centre of mass is over "
           "its feet: makes up for the camera's tilt and PEAR's own lean."),
         {"auto": T("没有相机标定时打开，有标定时关闭（推荐）。", "On without a camera calibration, off with one (recommended)."),
          "com": T("总是校准：开场站定约 2 秒后锁定倾角；人开场站歪或一直在动会锁错。",
                   "Always: locks a tilt after ~2 s of standing; a person who starts crooked or moving locks a wrong one."),
          "off": T("不校准：完全依赖相机标定；没有标定时人整体前倾，机器人会往前迈步。",
                   "Never: relies on the camera calibration; without one the person leans and the robot walks forward.")},
         choices=(("auto", "自动", "Auto"), ("com", "总是", "Always"), ("off", "关闭", "Off"))),
    Item("floor", "view", "retarget", "choice", "ankle", "bridge", T("地面高度", "Floor height"),
         T("决定参考的骨盆高度。", "How the reference's pelvis height is set."),
         {"ankle": T("逐帧把最低的脚踝贴地：参考永远不离地，跳跃会变成原地下蹲（稳定，推荐）。",
                     "The lowest ankle on the floor every frame: never airborne, a jump becomes a crouch (steady, "
                     "recommended)."),
          "calib": T("按图像里双脚站立的地面线：双脚都离地时骨盆随之升高，可以做跳跃；需要 PEAR 和图像脚接触。",
                     "The floor line the feet stand on in the image: the pelvis rises when both feet leave it, jumps "
                     "come through; needs PEAR and image contact.")},
         choices=(("ankle", "贴地", "Ankle"), ("calib", "地面线", "Floor line"))),
    Item("heading", "view", "retarget", "choice", "start", "bridge", T("朝向归零", "Heading"),
         T("机器人的正前方对应人的哪个朝向。", "Which way of the person is the robot's forward."),
         {"start": T("以人开场时的朝向为正前方：人斜着站，机器人仍面向前方（推荐）。",
                     "The person's first heading: a person standing at an angle still has the robot face forward "
                     "(recommended)."),
          "camera": T("以面向相机为正前方：人斜着站，机器人也斜着。", "Facing the camera: an angled person angles the robot.")},
         choices=(("start", "开场", "Start"), ("camera", "相机", "Camera"))),
    # --------------------------------------------------------------------------------------------- motion: standing
    Item("foot_lock", "motion", "shaping", "bool", True, "live", T("脚锁", "Foot lock"),
         T("踩住的脚固定在落点、放平贴地，重新解腿部关节。下面的重心平衡、门控、放大、落位、前后对齐、锁位跟随和"
           "最小屈膝都依赖它。",
           "Planted feet stay where they landed, flat on the floor, and the legs are re-solved. The balance, gate, "
           "swing gain, landing, squaring, settling and knee bend below all work on it."),
         onoff("站着基本不迈步（长时间站立 25 → 2.5 步/分）。", "Hardly a step while standing (25 -> 2.5 steps/min "
               "in long holds).", "原样跟随重定向：单目把腿的前后估错，站着也会一直往前迈、漂移。",
               "Follows the retargeting as is: the legs' depth is misjudged and the robot keeps stepping forward."),
         sub="stand"),
    Item("min_knee_deg", "motion", "shaping", "number", 30.0, "live", T("站立屈膝", "Standing knee bend"),
         T("人站直时机器人膝盖弯多少。单目会把站直的人看成膝盖弯 40° 左右，这里先减掉这个偏差（按这个人站着时的样子"
           "自动学习），再让膝盖对准这个角度；下蹲按比站立多弯的部分保留。策略跟不住完全伸直的腿。",
           "How far the robot's knees bend while the person stands straight. A standing person is seen with the knees "
           "~40 deg bent: that bias is taken out (learned from how this person is seen standing) and the knees go to "
           "this angle; a squat keeps what it bends beyond standing. The policies cannot hold straight legs."),
         updown("蹲得更低更稳、迈步更少，但看起来像半蹲。", "Lower and steadier with fewer steps, but looks like a "
                "half squat.", "腿更直更像人站立，但更容易小碎步；低于 20° 明显变差。", "Straighter and more like "
                "standing, but more small steps; clearly worse below 20 deg.", "不调整：膝盖按识别结果（站直也弯约 40°）。",
                "No change: the knees as seen (~40 deg bent even standing straight)."),
         min=0.0, max=50.0, step=1.0, unit="°", zero=T("关闭", "Off"), sub="stand"),
    Item("symmetric", "motion", "policy", "bool", True, "live", T("对称推理", "Symmetric policy"),
         T("每步把镜像后的观测也送进策略一次，两次动作镜像平均：策略严格左右对称。训练时没有对称约束，每个检查点都"
           "带着自己的左右偏向（13k 站着向左倾约 2°、重心偏 4 cm，在训练环境里也一样）。",
           "Each step the policy also sees the mirrored observation and the two actions are averaged mirrored: the "
           "policy is exactly left-right symmetric. Trained without a symmetry term, every checkpoint has its own "
           "lean (13k: 2 deg to the left standing, the COM 4 cm off, in the training environment too)."),
         onoff("站正（左倾 2° → 0.03°），跟踪回报略升（0.818 → 0.834）；推理算两次。",
               "Upright (2 deg -> 0.03 deg), tracking return slightly up (0.818 -> 0.834); two inferences a step.",
               "策略原样输出，带着它学到的左右偏向。", "The policy as trained, with its learnt lean."),
         sub="stand"),
    Item("root_translation", "motion", "retarget", "bool", True, "bridge", T("跟随走动", "Follow walking"),
         T("人在画面里走动时，机器人是否跟过去。站着做动作时两者都是原地跟随；策略看不到位置，跟随靠生成的标准步子"
           "（先移重心再迈步），每走一对步子按机器人的位置重新瞄准。",
           "Whether the robot goes after the person walking about. Standing, both follow in place; the policy does not "
           "see positions, so it walks on generated steps (the weight over first), re-aimed after each pair."),
         onoff("人走几步，机器人跟着迈过去（真实走路录像上平均相距 25 cm，原地 38 cm）；踢腿不会被当成走动。"
               "单目深度误差约 15 cm。", "A few steps of the person, and the robot steps after them (25 cm apart on "
               "average on a real walk, 38 in place); kicks are not taken for walking. ~15 cm monocular depth error.",
               "原地表演：人走开机器人不动。两种都会在机器人漂离超过 25 cm、人站稳时自己走回去。",
               "In place: the robot stays when the person walks off. Either way a robot that drifted 25 cm walks back "
               "while the person stands still."), sub="stand"),
    # ------------------------------------------------------------------------------------------------ motion: moves
    Item("kick_assist", "motion", "shaping", "bool", True, "live", T("踢腿辅助", "Kick assist"),
         T("让抬腿、踢腿这类动作做得出来：参考要抬脚时先把重心移到另一只脚上（抬脚门控），落脚时把脚收回原位垂直落下"
           "（收腿落位），落在原位附近就锁回原位。",
           "Lets lifts and kicks through: before a foot lifts the weight moves over the other one (lift gate); coming "
           "down the foot is drawn back over where it stood and lands there (retraction, back home)."),
         onoff("踢腿能踢起来（抬脚约为人的 1.0 倍），踢完少补步；抬脚最多晚 0.4 秒。", "Kicks come out (about the "
               "person's height) with fewer steps after; a lift starts up to 0.4 s later.", "原样跟随：看到的重心转移"
               "不完整，踢腿常变成迈步（抬脚约为人的 0.5 倍），伸直的腿落在身体前方再补步。", "As perceived: the weight "
               "shift is partial, kicks often turn into steps (about half the height) and land ahead."),
         sub="action"),
    Item("foot_swing_gain", "motion", "shaping", "number", 1.3, "live", T("摆动放大", "Swing gain"),
         T("单脚站时摆动腿的髋屈乘以这个倍数，补偿策略只能跟到约 75% 的特点。",
           "On one foot the swinging hip's flexion is scaled by this: the policy reaches about 75 percent of a kick."),
         updown("踢得更高；超过 1.4 容易踢过头、落脚不稳。", "Higher kicks; above 1.4 they overshoot and land unsteadily.",
                "更忠实于参考，但机器人踢得比人低。", "Closer to the reference, but the robot kicks lower than the person.",
                "不放大。", "No gain."),
         min=1.0, max=1.6, step=0.05, unit="×", sub="action"),
    # ---------------------------------------------------------------------------------------- latency and smoothing
    Item("lookahead", "latency", "policy", "number", 11, "live", T("前瞻", "Lookahead"),
         T("策略提前看到的未来参考帧数（每帧 20 ms），也是机器人落后于人的主要延迟。",
           "Future reference frames the policy previews (20 ms each); also the main delay behind the person."),
         updown("更稳、迈步更少，但延迟更大（20 帧比 11 帧少约 1 步/分，多 180 ms）。", "Steadier with fewer steps, "
                "but later (20 frames: ~1 step/min fewer than 11, 180 ms more).", "更跟手，但策略预判不足，更容易小"
                "碎步。", "More responsive, but the policy sees less ahead and steps more.", "策略的全部窗口。",
                "The policy's whole window."),
         min=0.0, max=46.0, step=1.0, unit="frames", zero=T("全部", "Full")),
    Item("smoothing", "latency", "shaping", "choice", 1, "live", T("参考平滑", "Reference smoothing"),
         T("对参考做居中高斯平滑去掉动捕抖动；它要等未来帧，会增加延迟。",
           "A centred Gaussian over the reference against mocap jitter; it waits for future frames."),
         {"0": T("不平滑：最跟手，抖动直接传给机器人。", "Off: most responsive, the jitter reaches the robot."),
          "1": T("轻度（+80 ms，推荐）。", "Light (+80 ms, recommended)."),
          "2": T("中度（+140 ms）：更平顺，延迟更大。", "Medium (+140 ms): smoother and later."),
          "3": T("重度（+200 ms）：动作明显变钝。", "Strong (+200 ms): moves are visibly dulled.")},
         choices=((0, "关", "Off"), (1, "轻度", "Light"), (2, "中度", "Medium"), (3, "重度", "Strong"))),
    Item("latency_mode", "latency", "shaping", "choice", "legacy", "live", T("平滑方式", "Smoothing mode"),
         T("参考平滑怎样拿到它需要的未来帧。", "How the smoothing gets the future frames it needs."),
         {"legacy": T("标准：等齐未来帧再平滑，延迟 = 平滑半径。", "Standard: waits for them; the delay is the radius."),
          "preview": T("低时延：先用已到的帧平滑、未来帧到了再重算，不增加延迟，但最新几帧更抖。",
                       "Low latency: smooths with what has arrived and again when the rest comes; no delay, the "
                       "newest frames are noisier.")},
         choices=(("legacy", "标准", "Standard"), ("preview", "低时延", "Fast"))),
    Item("extra_buffer", "latency", "shaping", "number", 0, "live", T("抗抖缓冲", "Jitter buffer"),
         T("在前瞻之外再多缓冲几帧，应对动捕或网络卡顿。", "Extra frames buffered beyond the lookahead, against stalls."),
         updown("卡顿时不容易断流，但每帧多 20 ms 延迟。", "Fewer underruns in a stall, 20 ms more delay per frame.",
                "延迟最低；卡顿时可能缓冲不足。", "Lowest delay; a stall can run the buffer dry.", "不额外缓冲。",
                "No extra buffer."),
         min=0.0, max=25.0, step=1.0, unit="frames"),
    # ------------------------------------------------------------------------------------------------- flow, safety
    Item("trigger", "flow", "policy", "choice", "zone", "bridge", T("回合触发", "Round trigger"),
         T("什么启动一回合表演。", "What starts a round of the show."),
         {"zone": T("新的人进入站位区约 1.5 秒自动开始，也可以按开始按钮（需要站位标定）。",
                    "A new person in the zone ~1.5 s starts it, or the start button (needs the zone "
                    "calibration)."),
          "button": T("只用页面上的开始按钮。", "The page's start button only."),
          "auto": T("不分回合：一直跟随看到的人，没有时间限制；跌倒后原地复位。",
                    "No rounds: follow whoever is seen, no time limit; a fall resets in place.")},
         choices=(("zone", "站位区", "Zone"), ("button", "按钮", "Button"), ("auto", "常开", "Always")),
         scope="show"),
    Item("round_s", "flow", "policy", "number", 500.0, "live", T("回合时长", "Round length"),
         T("每回合多少秒后自动结束。", "Seconds after which a round ends by itself."),
         updown("表演时间更长。", "Longer rounds.", "更快轮换下一个人。", "The next person comes sooner.",
                "直到按结束按钮。", "Until the stop button."),
         min=0.0, max=1200.0, step=10.0, unit="s", zero=T("不限", "No limit"), scope="show"),
    Item("lost_stand_s", "flow", "policy", "number", 1.0, "live", T("丢人回站姿", "Back to stand when lost"),
         T("人丢失（出画、出界）多久后机器人回到站姿。", "How long the person may be lost (out of view or zone) before "
           "the robot goes back to its stand."),
         updown("短暂遮挡不会打断表演，但人走后机器人保持姿势更久。", "Brief occlusions do not interrupt, but the robot "
                "holds its pose longer after the person left.", "更快回站姿更安全，但遮挡一下就会中断。",
                "Back sooner and safer, but a brief occlusion interrupts.", "一直保持最后的姿势。",
                "Hold the last pose."),
         min=0.0, max=5.0, step=0.5, unit="s", zero=T("保持", "Hold")),
    Item("zone", "flow", "mocap", "choice", "off", "bridge", T("区域守卫", "Zone guard"),
         T("人走出开场位置为中心的 1 m 方框，或双脚长时间离地，就把帧标为无效，机器人回站姿（仅 PEAR）。",
           "A person leaving the 1 m square around where they started, or off the floor too long, makes the frames "
           "invalid and the robot goes back to its stand (PEAR only)."),
         {"feet": T("出界就停止跟随；单目深度方向余量只有几厘米，可能误触发。",
                    "Stops following out of the square; depth leaves only a few cm of margin and can trip it."),
          "off": T("不判断出界（推荐）。", "No zone check (recommended).")},
         choices=(("off", "关闭", "Off"), ("feet", "按双脚", "By the feet"))),
    # ------------------------------------------------------------------- the side panels' choices (saved, not shown)
    Item("perception", "", "mocap", "choice", "pear", "bridge", T("姿态估计", "Pose model"), T("", ""),
         choices=(("pear", "PEAR", "PEAR"), ("mediapipe", "MediaPipe", "MediaPipe")), panel=False),
    Item("policy", "", "policy", "path", "", "live", T("跟踪策略", "Policy"), T("", ""), panel=False),
)
BY_KEY = {item.key: item for item in ITEMS}
KEYS = tuple(BY_KEY)

# Where each value goes: BridgeOptions field (x2motion's process) or ShowCfg field (the session).
BRIDGE_FIELDS = {"camera_calib": "camera_calib", "level": "level", "floor": "floor", "heading": "heading",
                 "root_translation": "root_translation", "zone": "zone", "perception": "perception"}
SESSION_FIELDS = {"foot_lock": "foot_lock", "min_knee_deg": "foot_min_knee_deg", "symmetric": "symmetric", "foot_swing_gain": "foot_swing_gain",
                  "lookahead": "lookahead", "smoothing": "smoothing", "latency_mode": "latency_mode",
                  "extra_buffer": "extra_buffer", "trigger": "trigger", "round_s": "round_s", "lost_stand_s": "lost_stand_s"}
# Kick assist: one switch for three foot-lock mechanisms (their values when on: ShowCfg's defaults).
KICK_ON = {"foot_gate": True, "foot_retract_h": 0.12, "foot_home_radius": 0.20}
KICK_OFF = {"foot_gate": False, "foot_retract_h": 0.0, "foot_home_radius": 0.0}
# Settings the panel had before 2026-11-27; a saved file may still hold them: dropped silently, foot_gate kept as the
# kick assist. They run at fixed values now (ShowCfg / BridgeOptions defaults).
RETIRED = {"level_still", "level_track_s", "level_max_deg", "foot_balance", "foot_square", "foot_settle", "contact",
           "foot_retract_h", "foot_home_radius", "keypoint_smoothing",
           "entry_blend_s", "fall_pause_s", "foot_gate"}


def defaults() -> dict:
    return {item.key: item.default for item in ITEMS}


def warn(message: str) -> None:
    print(f"[config] {message}", file=sys.stderr, flush=True)


def _policy_in(value) -> str:
    """A saved policy path (relative to PolicyArena) as an absolute one; '' when it does not exist."""
    if not isinstance(value, str) or not value:
        return ""
    path = Path(value).expanduser()
    path = path if path.is_absolute() else ROOT / path
    return str(path) if path.exists() else ""


def _policy_out(value: str) -> str:
    try:
        return str(Path(value).resolve().relative_to(ROOT))
    except ValueError:
        return str(value)


def load(path: Path | None = None) -> dict:
    """The saved values: the built-in defaults, overridden by the file's valid entries."""
    values = defaults()
    path = Path(path or CONFIG_PATH)
    if not path.is_file():
        return values
    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001 (a broken file must not stop the show)
        warn(f"{path}: unreadable ({e}); using the built-in defaults")
        return values
    if not isinstance(raw, dict):
        warn(f"{path}: not a mapping; using the built-in defaults")
        return values
    for key, value in raw.items():
        if key == "version":
            continue
        if key == "foot_gate" and "kick_assist" not in raw and type(value) is bool:
            values["kick_assist"] = value
        if key in RETIRED:
            continue
        item = BY_KEY.get(key)
        if item is None:
            warn(f"{path}: unknown setting {key!r} ignored")
            continue
        if item.kind == "path":
            if _policy_in(value):
                values[key] = _policy_in(value)
            elif value:
                warn(f"{path}: {key} {value!r} not found; using the default")
            continue
        try:
            values[key] = item.check(value)
        except ValueError as e:
            warn(f"{path}: {e}; using the default {item.default!r}")
    return values


YAML_WORDS = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "~"}  # strings YAML reads as others


def _yaml(value) -> str:
    if value is True or value is False:
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:g}" if isinstance(value, float) else str(value)
    text = str(value)
    plain = text and all(c.isalnum() or c in "_-./" for c in text) and text.lower() not in YAML_WORDS
    try:
        float(text)
        plain = False  # a string that reads back as a number
    except ValueError:
        pass
    return text if plain else '"' + text.replace('"', '\\"') + '"'


def dump(values: dict) -> str:
    """The file's text: grouped, with each setting's name as a comment."""
    lines = ["# arena show / arena play 的默认配置（页面顶栏“控制面板”保存）。命令行参数只覆盖一次运行。",
             "# Defaults of arena show and arena play, saved from the page's control panel (top bar); command-line options",
             "# override them for one run. Unknown keys and bad values are ignored with a warning.",
             f"version: {VERSION}", "", "# 方案选择 / choices of the side panels"]
    for key in ("perception", "policy"):
        value = values.get(key, BY_KEY[key].default)
        lines.append(f"{key}: {_yaml(_policy_out(value) if key == 'policy' and value else value)}")
    for group, zh, en, *_ in GROUPS:
        lines += ["", f"# {zh} / {en}"]
        for item in ITEMS:
            if item.group == group and item.panel:
                lines.append(f"{item.key}: {_yaml(values.get(item.key, item.default))}  # {item.label['zh']}")
    return "\n".join(lines) + "\n"


def save(values: dict, path: Path | None = None) -> Path:
    """Write the file atomically (the values checked first)."""
    clean = {}
    for key, item in BY_KEY.items():
        value = values.get(key, item.default)
        clean[key] = value if item.kind == "path" else item.check(value)
    path = Path(path or CONFIG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dump(clean), encoding="utf-8")
    os.replace(tmp, path)
    return path


def bridge_kwargs(values: dict) -> dict:
    """BridgeOptions fields of the values (x2motion's process)."""
    return {f: values[k] for k, f in BRIDGE_FIELDS.items() if k in values}


def show_kwargs(values: dict) -> dict:
    """ShowCfg fields of the values (the session)."""
    out = {f: values[k] for k, f in SESSION_FIELDS.items() if k in values}
    if "lookahead" in out:
        out["lookahead"] = out["lookahead"] or None  # 0: the policy's whole window
    if "smoothing" in out:
        out["smoothing"] = float(out["smoothing"])
    if "kick_assist" in values:
        out.update(KICK_ON if values["kick_assist"] else KICK_OFF)
    return out


def current(options, show_cfg, policy_path=None) -> dict:
    """The values a running show has (BridgeOptions, ShowCfg)."""
    values = {}  # a field the object lacks (a stand-in bridge) reads as the default
    for key, f in BRIDGE_FIELDS.items():
        values[key] = getattr(options, f, BY_KEY[key].default)
    for key, f in SESSION_FIELDS.items():
        values[key] = getattr(show_cfg, f, BY_KEY[key].default)
    values["lookahead"] = int(values["lookahead"] or 0)
    values["smoothing"] = round(values["smoothing"])
    values["kick_assist"] = bool(getattr(show_cfg, "foot_gate", True))
    values["policy"] = str(policy_path) if policy_path else ""
    return values


def schema() -> dict:
    """What the page needs to draw the panel."""
    return {"version": VERSION, "path": str(CONFIG_PATH),
            "stages": [{"key": k, "label": T(zh, en), "summary": T(szh, sen)} for k, zh, en, szh, sen in STAGES],
            "groups": [{"key": k, "label": T(zh, en), "summary": T(szh, sen),
                        "subs": [{"key": s, "label": T(szh2, sen2)} for s, szh2, sen2 in subs]}
                       for k, zh, en, szh, sen, subs in GROUPS],
            "apply": {k: T(zh, en) for k, (zh, en) in APPLY.items()},
            "items": [item.schema() for item in ITEMS if item.panel],
            "side": [{"key": item.key, "stage": item.stage, "label": item.label} for item in ITEMS if not item.panel]}
