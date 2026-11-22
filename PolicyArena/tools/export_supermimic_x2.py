"""Export a SuperMimic GenCoord X2 actor checkpoint (``actor.pt``) as a Policy Arena ONNX policy.

SuperMimic's own exporter (``supermimic/runners/exporter.py``) needs the training env and bakes a motion clip into
the graph. Policy Arena feeds the reference itself, so this exports only the motion-task slice of the actor, built
from the same pieces SuperMimic's ``_SingleEncoderOnnx`` uses (``build_mlp``, ``_CudaGraphNormalization``) and
computing the same thing::

    actions = decoder(cat(tanh(encoder_motion(goal_norm(goal))), obs_norm(rep_state)))

Inputs (the ``supermimic`` layout recognises them by name, see ``policy_arena/policy.py``):

* ``rep_state`` (2J + 10): the gencoord state ``[z, g_b, v_b, w_b, q, qd]`` (``actor_obs = rep_state``, history 1);
* ``goal`` (N * (2J + 6)): N reference frames ``t, t+5, ...`` of ``[q, qd]``, then the N reference root
  orientations relative to the robot root as rot6d (the world-model-only ``rel_pos`` block is dropped).

Run it with SuperMimic's environment::

    ~/桌面/supermimic_ws/supermimic/.venv/bin/python -I tools/export_supermimic_x2.py \\
        RUN_DIR/actor.pt --out assets/agibot-x2-ultra/policies/NAME

It writes ``NAME.onnx`` and checks the ONNX output (onnx's reference evaluator) against the torch module on random
inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("actor", type=Path, help="SuperMimic actor checkpoint (actor.pt)")
    parser.add_argument("--out", type=Path, required=True, help="policy directory; the ONNX is named after it")
    parser.add_argument("--task", default="motion", help="encoder to export (default: motion)")
    parser.add_argument("--note", default="", help="free text stored in the ONNX metadata (e.g. iterations)")
    args = parser.parse_args()

    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator
    import torch
    import torch.nn as nn
    from supermimic.models import _CudaGraphNormalization, build_mlp

    sd = torch.load(args.actor, map_location="cpu", weights_only=True)

    def sub(prefix: str) -> dict:
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

    def mlp_dims(params: dict) -> tuple[int, tuple[int, ...], int]:
        linear = sorted((int(k.split(".")[0]), v.shape) for k, v in params.items() if k.endswith(".weight") and v.dim() == 2)
        return linear[0][1][1], tuple(s[0] for _, s in linear[:-1]), linear[-1][1][0]

    enc_sd, dec_sd = sub(f"encoders.{args.task}."), sub("decoder.")
    if not enc_sd:
        raise SystemExit(f"{args.actor}: no encoder {args.task!r}")
    goal_dim, hidden, latent = mlp_dims(enc_sd)
    dec_in, dec_hidden, action_dim = mlp_dims(dec_sd)
    obs_dim = sd["obs_normalizer._mean"].shape[-1]
    if dec_hidden != hidden or dec_in - latent != obs_dim:
        raise SystemExit(f"unexpected actor shapes: decoder input {dec_in} != latent {latent} + obs {obs_dim} "
                         "(history > 1 / proprio actors are not supported here)")
    J = action_dim
    if obs_dim != 2 * J + 10 or goal_dim % (2 * J + 6):
        raise SystemExit(f"not a gencoord rep_state actor: obs {obs_dim}, goal {goal_dim}, {J} actions")

    class Actor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.obs_normalizer = _CudaGraphNormalization(obs_dim)
            self.goal_normalizer = _CudaGraphNormalization(goal_dim)
            self.encoder = build_mlp(goal_dim, hidden, latent)
            self.decoder = build_mlp(latent + obs_dim, hidden, action_dim)

        def forward(self, rep_state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
            z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
            return self.decoder(torch.cat([z, self.obs_normalizer(rep_state)], dim=-1))

    actor = Actor()
    actor.obs_normalizer.load_state_dict(sub("obs_normalizer."))
    actor.goal_normalizer.load_state_dict(sub(f"goal_normalizers.{args.task}."))
    actor.encoder.load_state_dict(enc_sd)
    actor.decoder.load_state_dict(dec_sd)
    actor.eval()

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{out.name}.onnx"
    torch.onnx.export(actor, (torch.zeros(1, obs_dim), torch.zeros(1, goal_dim)), str(path), export_params=True,
                      opset_version=18, input_names=["rep_state", "goal"], output_names=["actions"], dynamo=False)

    model = onnx.load(str(path))
    meta = {
        "source": "supermimic GenCoord actor (motion encoder), exported by PolicyArena tools/export_supermimic_x2.py",
        "checkpoint": str(args.actor.expanduser().resolve()),
        "checkpoint_sha256": hashlib.sha256(args.actor.read_bytes()).hexdigest(),
        "goal_frames": str(goal_dim // (2 * J + 6)),
        "note": args.note,
    }
    for k, v in meta.items():
        model.metadata_props.add(key=k, value=v)
    onnx.save(model, str(path))

    rng = np.random.default_rng(0)
    sess = ReferenceEvaluator(str(path))
    worst = 0.0
    for _ in range(8):
        s = rng.standard_normal((1, obs_dim)).astype(np.float32)
        g = rng.standard_normal((1, goal_dim)).astype(np.float32)
        with torch.no_grad():
            ref = actor(torch.from_numpy(s), torch.from_numpy(g)).numpy()
        got = sess.run(None, {"rep_state": s, "goal": g})[0]
        worst = max(worst, float(np.abs(got - ref).max()))
    if worst > 1e-4:
        raise SystemExit(f"ONNX vs torch mismatch {worst:.2e}")
    print(json.dumps({"onnx": str(path), "rep_state": obs_dim, "goal": goal_dim, "actions": action_dim,
                      "hidden": hidden, "latent": latent, "max_abs_diff": worst, **meta}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
