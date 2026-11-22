"""Policies.

A policy is any of
  * a model file ``walk.onnx`` / ``walk.pt`` (TorchScript), with an optional ``walk.yaml`` next to it,
  * a yaml spec (``model:`` or ``plugin:``), or
  * a directory with ``policy.yaml`` (or with a single model file).

Everything not written down is filled in, in this order (later wins):

  1. built-in defaults:   control_dt 0.02, layout supermimic, action {scale: auto, offset: default, control: position}
  2. the ``policy:`` section of the robot.yaml of the policy's robot (the nearest ancestor configuration, or ``robot:``)
  3. the policy's yaml
  then, at load time:
  * joint_names / default_joint_pos: the robot's joint order / default pose
  * action.scale ``auto``: 0.25 * effort limit / kp per joint (mjlab), from the robot's actuators
  * inputs: derived by the ``layout`` from the model's input sizes (ONNX) or ``obs_dims`` (TorchScript / plugin)

Spec keys (all optional for a model file under a robot configuration directory)::

    name: walk                         # display name (default: file stem / directory name)
    robot: ../robots/g1                # robot (dir / robot.yaml / MJCF), relative to this file; default: the nearest ancestor robot.yaml
    variant: heavy                     # robot variant to run on by default
    format: onnx                       # onnx | torchscript | plugin (default: from the model suffix)
    model: walk.onnx                   # onnx / torchscript file
    plugin: my_policy.py:MyPolicy      # plugin only: file.py:ClassName
    plugin_args: {}                    # plugin only: keyword arguments for the class
    control_dt: 0.02                   # policy period (s); must be a multiple of the MJCF timestep
    joint_names: [...]                 # policy joint order (default: robot joint order)
    default_joint_pos: [...]           # list in policy order or {regex: value} (default: robot default)
    action:
      scale: auto                      # auto | scalar | list (policy order) | {regex: value}
      offset: default                  # default (= default_joint_pos) | zero | list / dict
      clip: null                       # clip of the raw network output, [lo, hi]
      control: position                # position: write the target into position actuators
                                       # pd: torque = kp (target - q) - kd qd into motor actuators each physics step
      kp: null                         # pd only: scalar / list / dict
      kd: null
    layout: supermimic                 # how to build ``inputs`` when they are not listed (see LAYOUTS)
    obs_dims: {obs_hist: 930, goal: 680}   # input sizes for the layout when the model does not tell (TorchScript)
    inputs:                            # explicit: model input name -> observation group (see obs.py), in call order
      obs: {history: 0, terms: [...]}
    output: null                       # model output name (default: the first output)
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from policy_arena.core.robot import find_robot_directory, find_robot_file, load_robot_spec

MODEL_SUFFIXES = {".onnx": "onnx", ".pt": "torchscript"}
YAML_SUFFIXES = (".yaml", ".yml")


def sidecar(model: Path) -> Path | None:
    """Optional YAML configuration next to an explicitly selected model file."""
    for suffix in YAML_SUFFIXES:
        config = model.with_suffix(suffix)
        if config.is_file():
            return config
    return None


BUILTIN_DEFAULTS: dict = {
    "control_dt": 0.02,
    "layout": "supermimic",
    "action": {"scale": "auto", "offset": "default", "control": "position"},
}
SPEC_KEYS = {"name", "robot", "variant", "format", "model", "plugin", "plugin_args", "control_dt", "joint_names", "default_joint_pos",
             "action", "layout", "obs_dims", "inputs", "output"}


@dataclass
class ActionSpec:
    scale: Any = "auto"
    offset: Any = "default"
    clip: list[float] | None = None
    control: str = "position"
    kp: Any = None
    kd: Any = None


@dataclass
class PolicySpec:
    dir: Path
    name: str
    format: str
    inputs: dict[str, dict] | None = None  # None: derived by the layout
    robot: Path | None = None  # the robot the policy was trained on (its interface defaults come from it)
    variant: str | None = None
    model: Path | None = None
    plugin: str | None = None
    plugin_args: dict = field(default_factory=dict)
    control_dt: float = 0.02
    joint_names: list[str] | None = None
    default_joint_pos: Any = None
    action: ActionSpec = field(default_factory=ActionSpec)
    layout: str | None = None
    obs_dims: dict[str, int] | None = None
    output: str | None = None
    source: Path | None = None  # the file the policy was loaded from
    extra: dict = field(default_factory=dict)


def deep_merge(a: dict, b: dict) -> dict:
    """b over a; nested dicts are merged, everything else is replaced."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def locate_policy(path: str | Path) -> tuple[Path | None, Path | None]:
    """-> (yaml, model file); at least one is set."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        if (p / "policy.yaml").is_file():
            return p / "policy.yaml", None
        models = sorted(f for f in p.iterdir() if f.suffix in MODEL_SUFFIXES)
        if len(models) == 1:
            return sidecar(models[0]), models[0]
        raise FileNotFoundError(f"{p}: a policy directory needs a policy.yaml or exactly one model file "
                                f"({', '.join(MODEL_SUFFIXES)}); found {[m.name for m in models]}")
    if not p.exists():
        raise FileNotFoundError(f"policy {p} not found")
    if p.suffix in YAML_SUFFIXES:
        return p, None
    if p.suffix in MODEL_SUFFIXES:
        return sidecar(p), p
    raise ValueError(f"{p}: a policy is a model file ({', '.join(MODEL_SUFFIXES)}), a yaml spec or a directory")


def load_policy_spec(path: str | Path) -> PolicySpec:
    yml, model = locate_policy(path)
    d = (yaml.safe_load(yml.read_text()) or {}) if yml else {}
    if not isinstance(d, dict):
        raise TypeError(f"{yml}: expected a mapping")
    root = (yml or model).parent
    where = yml or model

    # Robot paths in YAML are relative to the policy configuration.
    robot = (root / Path(d["robot"]).expanduser()).resolve() if d.get("robot") else find_robot_directory(root)
    robot_defaults: dict = {}
    if robot is not None:
        f = find_robot_file(robot)
        if f.suffix in YAML_SUFFIXES:
            robot_defaults = load_robot_spec(f).policy
    bad = [k for k in robot_defaults if k not in SPEC_KEYS or k in ("name", "robot", "model", "plugin")]
    if bad:
        raise ValueError(f"{robot}: robot.yaml policy: unsupported keys {bad}")
    d = deep_merge(deep_merge(BUILTIN_DEFAULTS, robot_defaults), d)

    if model is None and d.get("model"):
        model = (root / d["model"]).resolve()
    fmt = d.get("format")
    if fmt is None:
        fmt = MODEL_SUFFIXES.get(model.suffix, "torchscript") if model is not None else "plugin" if d.get("plugin") else None
    if fmt not in ("onnx", "torchscript", "plugin"):
        raise ValueError(f"{where}: format must be onnx | torchscript | plugin (got {fmt!r}; give model: or plugin:)")
    if fmt != "plugin" and model is None:
        raise ValueError(f"{where}: format {fmt} needs a model file")
    if yml is not None and yml.name == "policy.yaml":
        default_name = root.name
    else:
        default_name = (model if yml is None or model is not None and sidecar(model) == yml else yml).stem
    act = d.get("action") or {}
    unknown = [k for k in act if k not in ActionSpec.__dataclass_fields__]
    if unknown:
        raise ValueError(f"{where}: unknown action keys {unknown}")
    obs_dims = d.get("obs_dims") or (d.get("source") or {}).get("obs_dims")
    return PolicySpec(
        dir=root,
        name=str(d.get("name") or default_name),
        format=fmt,
        inputs=d.get("inputs"),
        robot=robot,
        variant=d.get("variant"),
        model=model,
        plugin=d.get("plugin"),
        plugin_args=d.get("plugin_args", {}) or {},
        control_dt=float(d["control_dt"]),
        joint_names=d.get("joint_names"),
        default_joint_pos=d.get("default_joint_pos"),
        action=ActionSpec(**act),
        layout=d.get("layout"),
        obs_dims={str(k): int(v) for k, v in obs_dims.items()} if obs_dims else None,
        output=d.get("output"),
        source=where,
        extra={k: v for k, v in d.items() if k not in SPEC_KEYS},
    )


# ---------------------------------------------------------------------- observation layouts

LAYOUTS: dict[str, Callable[[dict[str, int], int], dict]] = {}


def register_layout(name: str):
    """A layout maps the model's input sizes ({input name: size}) and the number of policy joints to ``inputs``."""

    def deco(fn):
        LAYOUTS[name] = fn
        return fn

    return deco


SUPERMIMIC_PROPRIO = ["joint_pos_rel", "joint_vel_rel", "base_ang_vel", "projected_gravity", "last_action"]
SUPERMIMIC_FEATURES = ["joint_pos_rel", "joint_vel", "root_projected_gravity", "root_ang_vel_b", "root_lin_vel_heading", "root_height"]
ANCHOR_TERMS = ["motion_anchor_pos_b", "motion_anchor_ori_b"]  # 3 + 6


# SuperMimic GenCoord (rep_state actor, tools/export_supermimic_x2.py): the actor sees the gencoord state and a strided
# window of N reference frames t, t + stride, ... (SuperMimic's NUM_GOAL_FRAMES / GOAL_FRAME_STRIDE).
GENCOORD_STATE = ["root_height", "projected_gravity", "base_lin_vel", "base_ang_vel", "joint_pos", "joint_vel"]
GENCOORD_GOAL_STRIDE = 5


@register_layout("supermimic")
def supermimic_layout(dims: dict[str, int], n_joints: int) -> dict:
    """SuperMimic: ``obs_hist`` = H frames of [q - q0, qd, base ang vel, gravity, last action] (3J + 6 each, term-major);
    ``goal`` = K future reference frames of [q - q0, qd, gravity, ang vel, heading lin vel, height] (2J + 10 each),
    plus the 9 anchor terms when trained with anchor observations. H, K and the anchor flag follow from the sizes.

    SuperMimic GenCoord actors (inputs ``rep_state`` and ``goal``) go to :func:`supermimic_gencoord_layout`."""
    if set(dims) == {"rep_state", "goal"}:
        return supermimic_gencoord_layout(dims, n_joints)
    if set(dims) != {"obs_hist", "goal"}:
        raise ValueError(f"layout supermimic expects the inputs obs_hist and goal (or rep_state and goal); the model has "
                         f"{sorted(dims)}")
    J = n_joints
    per_obs, per_goal = 3 * J + 6, 2 * J + 10
    H, r = divmod(dims["obs_hist"], per_obs)
    if r or H < 1:
        raise ValueError(f"layout supermimic: obs_hist has {dims['obs_hist']} values, not a multiple of 3J+6 = {per_obs} "
                         f"(J = {J} policy joints): a different robot or observation design")
    g = dims["goal"]
    if g % per_goal == 0:
        K, anchor = g // per_goal, False
    elif g > 9 and (g - 9) % per_goal == 0:
        K, anchor = (g - 9) // per_goal, True
    else:
        K, anchor = 0, False
    if K < 1:
        raise ValueError(f"layout supermimic: goal has {g} values, neither K*(2J+10) nor K*(2J+10)+9 with 2J+10 = {per_goal} "
                         f"(J = {J} policy joints)")
    goal = [{"name": "motion_future", "frames": K, "features": list(SUPERMIMIC_FEATURES)}] + (list(ANCHOR_TERMS) if anchor else [])
    return {
        "obs_hist": {"history": H, "flatten": "term_major", "terms": list(SUPERMIMIC_PROPRIO)},
        "goal": {"terms": goal},
    }


@register_layout("supermimic_gencoord")
def supermimic_gencoord_layout(dims: dict[str, int], n_joints: int) -> dict:
    """SuperMimic GenCoord, ``actor_obs = rep_state``: ``rep_state`` = [root height, gravity, base lin vel, base ang vel
    (body frame), q, qd] (2J + 10); ``goal`` = N reference frames t, t+5, ... of [q, qd] (frame-major), then the N
    reference root orientations relative to the robot's root as rot6d (N * (2J + 6) in all)."""
    if set(dims) != {"rep_state", "goal"}:
        raise ValueError(f"layout supermimic_gencoord expects the inputs rep_state and goal; the model has {sorted(dims)}")
    J = n_joints
    if dims["rep_state"] != 2 * J + 10:
        raise ValueError(f"layout supermimic_gencoord: rep_state has {dims['rep_state']} values, not 2J+10 = {2 * J + 10} "
                         f"(J = {J} policy joints)")
    N, r = divmod(dims["goal"], 2 * J + 6)
    if r or N < 1:
        raise ValueError(f"layout supermimic_gencoord: goal has {dims['goal']} values, not a multiple of 2J+6 = {2 * J + 6} "
                         f"(J = {J} policy joints)")
    window = {"name": "motion_future", "frames": N, "step": GENCOORD_GOAL_STRIDE}
    return {
        "rep_state": {"terms": list(GENCOORD_STATE)},
        "goal": {"terms": [{**window, "features": ["joint_pos", "joint_vel"]},
                           {**window, "features": ["root_ori_rel_rot6d"]}]},
    }


def resolve_inputs(spec: PolicySpec, backend: Backend, n_joints: int) -> dict[str, dict]:
    """The observation groups of a policy: listed in the spec, or derived by its layout from the input sizes."""
    if spec.inputs is not None:
        return dict(spec.inputs)
    dims = model_input_dims(backend) or spec.obs_dims
    if not dims:
        if spec.format == "plugin":
            return {}  # the plugin builds its own observation
        raise ValueError(f"{spec.name}: no inputs listed and the model does not report input sizes; give obs_dims "
                         "({input name: size}) or inputs in the policy's yaml")
    if not spec.layout:
        raise ValueError(f"{spec.name}: no inputs listed and no layout")
    if spec.layout not in LAYOUTS:
        raise ValueError(f"{spec.name}: unknown layout {spec.layout!r} (known: {sorted(LAYOUTS)})")
    return LAYOUTS[spec.layout](dims, n_joints)


def model_input_dims(backend: Backend) -> dict[str, int] | None:
    shapes = getattr(backend, "input_shapes", None) or {}
    dims = {k: s[-1] for k, s in shapes.items() if s and isinstance(s[-1], int)}
    return dims if shapes and len(dims) == len(shapes) else None


# ---------------------------------------------------------------------- back ends


class Backend(Protocol):
    input_shapes: dict

    def reset(self) -> None: ...
    def check(self, inputs: dict[str, dict]) -> None: ...
    def __call__(self, inputs: dict[str, np.ndarray], agent: Any) -> np.ndarray: ...


class OnnxBackend:
    def __init__(self, spec: PolicySpec):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError("ONNX policies need onnxruntime (pip install onnxruntime)") from e
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.name = spec.name
        self.sess = ort.InferenceSession(str(spec.model), so, providers=["CPUExecutionProvider"])
        self.input_shapes = {i.name: i.shape for i in self.sess.get_inputs()}
        outs = [o.name for o in self.sess.get_outputs()]
        self.output = spec.output or outs[0]
        if self.output not in outs:
            raise ValueError(f"{spec.name}: output {self.output!r} not in {outs}")

    def check(self, inputs: dict[str, dict]) -> None:
        names = list(self.input_shapes)
        if sorted(names) != sorted(inputs):
            raise ValueError(f"{self.name}: ONNX inputs {names} vs policy inputs {list(inputs)}")

    def reset(self) -> None:
        pass

    def __call__(self, inputs, agent) -> np.ndarray:
        return np.asarray(self.sess.run([self.output], inputs)[0]).reshape(-1)


class TorchScriptBackend:
    def __init__(self, spec: PolicySpec):
        try:
            import torch
        except ImportError as e:
            raise ImportError("TorchScript policies need torch (pip install 'policy-arena[torch]')") from e
        self.torch = torch
        torch.set_num_threads(1)
        self.module = torch.jit.load(str(spec.model), map_location="cpu").eval()
        self.input_shapes = {}

    def check(self, inputs: dict[str, dict]) -> None:
        pass

    def reset(self) -> None:
        if hasattr(self.module, "reset"):
            self.module.reset()

    def __call__(self, inputs, agent) -> np.ndarray:
        with self.torch.no_grad():  # positional, in the order of the inputs
            out = self.module(*[self.torch.from_numpy(v) for v in inputs.values()])
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().cpu().numpy().reshape(-1)


class PluginBackend:
    """``plugin: file.py:Class``. The class is built as ``Class(spec=PolicySpec, robot=Robot, **plugin_args)`` and
    must provide ``act(inputs: dict[str, np.ndarray], agent) -> np.ndarray`` (raw action, policy joint order);
    ``reset()`` is optional. ``inputs`` holds the observation groups (listed, or derived by the layout from
    ``obs_dims``; empty when neither is given); the agent gives access to the raw simulator state (agent.data,
    agent.robot) and the reference (agent.ref, agent.frame).
    """

    def __init__(self, spec: PolicySpec, robot):
        if not spec.plugin or ":" not in spec.plugin:
            raise ValueError(f"{spec.name}: plugin must be 'file.py:ClassName'")
        file, cls = spec.plugin.rsplit(":", 1)
        path = (spec.dir / file).resolve()
        mod_name = f"policy_arena_plugin_{abs(hash(str(path)))}"
        ms = importlib.util.spec_from_file_location(mod_name, path)
        if ms is None or ms.loader is None:
            raise ImportError(f"cannot import {path}")
        mod = importlib.util.module_from_spec(ms)
        sys.modules[mod_name] = mod
        ms.loader.exec_module(mod)
        self.obj = getattr(mod, cls)(spec=spec, robot=robot, **spec.plugin_args)
        self.input_shapes = {}

    def check(self, inputs: dict[str, dict]) -> None:
        pass

    def reset(self) -> None:
        if hasattr(self.obj, "reset"):
            self.obj.reset()

    def __call__(self, inputs, agent) -> np.ndarray:
        return np.asarray(self.obj.act(inputs, agent), dtype=np.float64).reshape(-1)


def make_backend(spec: PolicySpec, robot) -> Backend:
    if spec.format == "onnx":
        return OnnxBackend(spec)
    if spec.format == "torchscript":
        return TorchScriptBackend(spec)
    return PluginBackend(spec, robot)
