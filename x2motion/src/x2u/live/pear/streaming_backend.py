"""`./pear run` 的逐帧计算，改成帧级 API。

这个文件唯一的职责是把 `OnnxBackend.run()` 的**文件循环**（读 mp4 → 循环 →
写四个 npz）拆成**一次一帧**，好让 ROS 回调直接喂进来。算术一个字节都不改。

对照原文件 `pear_anim/backends/onnx_backend.py:166-198`。`infer()` 与那段
逐行同构，包括：
  - `if bbox is None or idx % interval == 0` 这个条件的**两个**分支
    （首帧必检；之后按间隔检）
  - 丢检时 `b = bbox or 全幅` —— 沿用上一个框，首帧丢检才退化成全幅
  - `detector_ran` 记的是 `idx % interval == 0`，即**检测器跑没跑**，
    不是**检到没检到**。丢检的那帧照样 True。这是原样照抄，不是 bug；
    下游 `pear.quality()` 的 detector_ran_count 依赖这个语义。

新增的 `detector_hit` / `detector_score` / `detector_persons` 描述的是**这一帧实际
用的那个 bbox 的来历**，所以是"粘滞"的：中间没跑检测的帧沿用上一次检测的结论。
不这么做的话 interval=3 时三帧里有两帧 hit 恒为 False —— 那不是"没有人"，
只是"这帧没问"，看的人会当成故障。粘滞语义也正好直接回答
`smplx2robot/pear.py:132` 的 `fallback_bbox_frames()` 至今在用启发式反推的那件事：
这个框到底是真检出来的，还是丢检后沿用/兜底的。
这三个字段只进消息、不参与任何计算，不影响与 ./pear 的逐位一致性。

不复制的只有一件事：原版每帧 append 进列表、最后 stack 成 npz。流式没有"最后"，
所以 `infer()` 直接把该帧的 14 个 decoded 数组返回给调用方。

三个 InferenceSession 在 `__init__` 里建好（权重 3.1 GB，加载约 5 s）。
每帧重建就是每帧 5 s。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from .neutral_fk import NeutralFK

# 推理核心的位置：**本工程自己的 vendor/**，不再索引别的仓库。
# vendor/pear_anim 是从上游逐字节拷贝来的（台账 vendor/VENDOR.md，
# 漂移检查 tools/check_vendor.py，已进 build.sh）。
# parents[4] 是 hri_runtime。env.sh 正常会显式传 PEAR_SRC 进来，这只是兜底。
DEFAULT_PEAR_SRC = Path(__file__).resolve().parent  # x2motion: pear_anim vendored alongside


def pear_src() -> Path:
    return Path(os.environ.get("PEAR_SRC", str(DEFAULT_PEAR_SRC)))


def _import_pear():
    """把 pear_anim 挂上 sys.path 并取出需要的符号。

    `numpy_ops` 的模块 docstring 明令禁止"清理"里面的算术——重排一个表达式会
    翻转插值权重、让关节移 0.8 mm。所以 vendor 里那份是**逐字节拷贝**，
    这里是 import，不是抄第二遍。
    """
    src = pear_src()
    if not (src / "pear_anim").is_dir():
        raise RuntimeError(
            f"PEAR_SRC={src} 下没有 pear_anim 包。\n"
            f"它应该指向 hri_runtime/vendor/pear_anim。"
            f"没有的话：python3 tools/check_vendor.py --update")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from pear_anim.backends.onnx_backend import (EHM_ONNX, PEAR_ONNX,  # noqa: E402
                                                 YOLOX_ONNX, OnnxBackend,
                                                 _providers)
    from pear_anim.numpy_ops import (crop_bbox, decode_outputs,  # noqa: E402
                                     yolox_postprocess, yolox_preprocess)
    return dict(EHM_ONNX=EHM_ONNX, PEAR_ONNX=PEAR_ONNX, YOLOX_ONNX=YOLOX_ONNX,
                OnnxBackend=OnnxBackend, _providers=_providers,
                crop_bbox=crop_bbox, decode_outputs=decode_outputs,
                yolox_postprocess=yolox_postprocess,
                yolox_preprocess=yolox_preprocess)


# 姿态后端。EHM 是原来那张 136 MB 的 ONNX；neutral_fk 是官方中性 SMPL-X
# 骨架上的刚性 FK（见 neutral_fk.py）。默认走 FK：`atc` 转不动 EHM，昇腾上
# 没有它，所以能上板的那条路必须是平时就在跑的那条。
POSE_EHM = "ehm"
POSE_NEUTRAL_FK = "neutral_fk"
POSE_BACKENDS = (POSE_NEUTRAL_FK, POSE_EHM)

# PearFrame.msg 里 14 个 decoded 数组的字段名，顺序即消息里的顺序。
DECODED_KEYS = ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose",
                "betas", "expression", "hand_scale", "head_scale",
                "flame_pose", "flame_jaw_pose", "flame_eye_pose", "flame_eyelid",
                "flame_shape", "flame_expression")


class ProviderError(RuntimeError):
    """CUDA EP 没能真正生效。"""


class StreamingPear:
    """逐帧跑 YOLOX → PEAR → (中性 FK | EHM)。非线程安全：只在推理线程里用。"""

    def __init__(self, detector_interval: int = 3, require_cuda: bool = True,
                 pose_backend: str = POSE_NEUTRAL_FK):
        if pose_backend not in POSE_BACKENDS:
            raise ValueError(f"pose_backend 只能是 {POSE_BACKENDS}，收到 {pose_backend!r}")
        self.pose_backend = pose_backend
        ops = _import_pear()
        self._crop_bbox = ops["crop_bbox"]
        self._decode_outputs = ops["decode_outputs"]
        self._yolox_preprocess = ops["yolox_preprocess"]
        self._yolox_postprocess = ops["yolox_postprocess"]

        # 复用 available()：它把 onnxruntime 是否装了、三个 onnx 在不在、
        # **cv2 版本是否 ∈ [4.9, 4.13)** 一起查了。cv2 4.13 会让 bbox 移 0.14 px，
        # 越过 0.05 px 的分叉线——它拒绝运行是对的，别绕过去。
        ok, reason = ops["OnnxBackend"]().available()
        if not ok and self.pose_backend == POSE_NEUTRAL_FK:
            # available() 把三个 onnx 一起查了，其中 EHM 走 FK 时一次都不会加载。
            # "EHM 不在也能跑"正是这条路线存在的理由（昇腾上 atc 转不出它，
            # 那台机器上就是没有这个文件），所以缺的**只有**它时放行。
            # 别的都不放：onnxruntime 没装、cv2 版本越界、YOLOX/PEAR 缺失，
            # 每一条都仍然照旧拦死。
            prefix = "missing ONNX model(s): "
            if reason.startswith(prefix):
                missing = {n.strip() for n in reason[len(prefix):].split(",")}
                if missing == {Path(ops["EHM_ONNX"]).name}:
                    ok, reason = True, f"ready（{reason}，但走 {POSE_NEUTRAL_FK}，用不到）"
        if not ok:
            raise RuntimeError(f"onnx backend 不可用：{reason}")
        self.available_reason = reason

        import onnxruntime as ort

        # 必须走 _providers()，不能自己拼列表：它内含 preload_dlls()，
        # 少了这一步 CUDAExecutionProvider 会**静默**掉回 CPU（慢 20 倍），
        # 而且里面钉着 use_tf32=0（TF32 开着 bbox 会移 0.078 px）。
        providers = ops["_providers"]()
        t0 = time.perf_counter()
        self.det = ort.InferenceSession(str(ops["YOLOX_ONNX"]), providers=providers)
        self.par = ort.InferenceSession(str(ops["PEAR_ONNX"]), providers=providers)
        # EHM 只在被点名时才建：那张图 136 MB，加载几秒、常驻显存，
        # 而走 FK 的时候它一次都不会被调用。
        self.ehm = (ort.InferenceSession(str(ops["EHM_ONNX"]), providers=providers)
                    if self.pose_backend == POSE_EHM else None)
        self.fk = NeutralFK() if self.pose_backend == POSE_NEUTRAL_FK else None
        self.load_s = time.perf_counter() - t0

        self.providers = list(self.det.get_providers())
        self.requested_providers = providers
        if require_cuda and "CUDAExecutionProvider" not in self.providers:
            raise ProviderError(
                "CUDAExecutionProvider 没有生效，实际是 "
                f"{self.providers}。CPU 下 net 539 ms / detector 554 ms，"
                "约 1.9 fps，实时链路没有意义。\n"
                "常见原因：onnxruntime-gpu 未装，或 CUDA 12 的 .so 被系统 CUDA 13 抢先——"
                "后者用 PEAR_CUDA_LIB_DIR 指到 cu12 的目录。\n"
                "确实想在 CPU 上空跑就把参数 require_cuda 设成 false。")

        self._par_in = self.par.get_inputs()[0].name
        self._par_names = [o.name for o in self.par.get_outputs()]
        self._det_in = self.det.get_inputs()[0].name
        self._ehm_names = ([i.name for i in self.ehm.get_inputs()]
                           if self.ehm is not None else [])

        self.detector_interval = max(1, int(detector_interval))
        self.bbox = None          # 唯一的跨帧状态，与 ./pear 一致
        self.idx = 0
        self.misses = 0
        # 跟着 bbox 一起走的"这个框的来历"，粘滞到下一次检测为止。
        # 它们只进消息，不参与任何计算，所以不影响与 ./pear 的逐位一致性。
        self.hit, self.score, self.persons = False, 0.0, 0

    # 便于事后追责：实际生效的 provider 与钉住的选项，会进 PearStreamInfo。
    def provider_options_str(self) -> str:
        parts = []
        for p in self.requested_providers:
            if isinstance(p, tuple):
                parts.append(f"{p[0]}:{p[1]}")
        return ", ".join(parts)

    def infer(self, frame_bgr) -> dict:
        """跑一帧。返回 PearFrame 需要的全部内容（numpy，未展平）。"""
        idx, interval = self.idx, self.detector_interval
        detector_ran = (idx % interval == 0)
        det_ms = 0.0

        # --- onnx_backend.py:166-178 逐行同构 -------------------------------
        if self.bbox is None or detector_ran:
            t_det = time.perf_counter()
            x, ratio = self._yolox_preprocess(frame_bgr)
            out = self.det.run(None, {self._det_in: x})[0]
            b, s, n = self._yolox_postprocess(out, ratio, frame_bgr.shape[:2])
            det_ms = (time.perf_counter() - t_det) * 1000
            if b is None:
                # 与 torch backend 同样的退化：沿用上一个框，首帧丢检才用全幅。
                self.misses += 1
                b = self.bbox or [0.0, 0.0,
                                  float(frame_bgr.shape[1]), float(frame_bgr.shape[0])]
                self.hit, self.score, self.persons = False, 0.0, 0
            else:
                self.hit, self.score, self.persons = True, float(s), int(n)
            self.bbox = b

        patch = self._crop_bbox(frame_bgr, self.bbox)
        t_net = time.perf_counter()
        vals = self.par.run(None, {self._par_in: patch})
        net_ms = (time.perf_counter() - t_net) * 1000
        raw = {n: v for n, v in zip(self._par_names, vals)}
        dec = self._decode_outputs(raw)

        # 这一段是唯一与 ./pear 不同构的地方：EHM 被换成了中性骨架刚性 FK。
        # 计时仍然记进 ehm_ms —— 它是"出 joints 这一步花了多久"，换了实现
        # 也还是同一个量，改字段名只会让新旧 clip 没法比。
        t_ehm = time.perf_counter()
        if self.fk is not None:
            j = self.fk(dec)                          # (145, 3)
        else:
            j = self.ehm.run(None, {n: dec[n].astype(np.float32)
                                    for n in self._ehm_names})[0][0]
        ehm_ms = (time.perf_counter() - t_ehm) * 1000
        # --- 同构到此为止 ----------------------------------------------------

        self.idx += 1
        return {
            "frame_id": idx,
            "bbox": list(self.bbox),
            "detector_ran": detector_ran,
            "detector_hit": self.hit,
            "detector_score": self.score,
            "detector_persons": self.persons,
            "detector_ms": det_ms,
            "net_ms": net_ms,
            "ehm_ms": ehm_ms,
            "joints": j,                                  # (145, 3)
            # 原版这里是 `dec_l[k].append(v[0])`，即丢掉 batch 轴；照做。
            "decoded": {k: dec[k][0] for k in DECODED_KEYS},
            "patch": patch,                               # (1,3,256,256)，viz 用
        }
