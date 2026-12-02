"""**这个文件是 hri_runtime 自己写的，不是拷贝。**（台账里标了 OURS）

上游的 `backends/__init__.py` 是个注册表，`from .torch_backend import TorchBackend`
一上来就 import torch。我们这条链路里没有 torch，也不需要 backend 选择——
用哪个后端在第一阶段就定死了（ONNX + CUDA EP，CPU 慢 20 倍，宁可拒绝启动）。

这里不去改拷贝过来的那份（vendor 的纪律是一个字符都不动），而是另写一个薄壳子：
改写与新增分得开，台账才说得清哪些字节是上游的。
"""
from __future__ import annotations

from .base import Backend, JobRequest, JobResult

__all__ = ["Backend", "JobRequest", "JobResult"]
