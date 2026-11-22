"""Export MorphMimic's X2 Ultra training scene as the Policy Arena robot package ``assets/agibot-x2-ultra-mm``.

MorphMimic's own exporter (``deploy/sim2sim/export_assets.py``) builds the whole training env, which needs the
training clips (``--subset-yaml``) and CUDA. The scene does not depend on them: this builds only the env's scene
(mjlab ``Scene`` of ``morphmimic_env_cfg("x2", eval=True)``: the robot with AgiBot's RL actuators, armature and
friction loss, the floor at the evaluation friction) on the CPU, applies the training solver options and writes it
with the exporter's own ``write_scene_xml``. It then runs the exporter's checks: the written XML compiles to the
same model as the trained one (``check_same_model``) and the anchor FK of the policy's constants (``x2.json``)
matches MuJoCo (``check_fk``).

Run it with MorphMimic's export environment (``uv sync --group export``)::

    cd ~/桌面/morphmimic
    UV_PROJECT_ENVIRONMENT=.venv-export uv run --frozen --group export python \\
        ~/桌面/PolicyArena/tools/export_x2_mm_scene.py --out ~/桌面/PolicyArena/assets/agibot-x2-ultra-mm

It writes ``scene.xml`` and ``meshes/`` into ``--out`` (robot.yaml is maintained by hand next to them) and prints
the source model's sha256 and MorphMimic's commit for robot.yaml's ``source``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="robot package directory (scene.xml, meshes/)")
    parser.add_argument("--morphmimic", type=Path, default=Path.cwd(), help="MorphMimic checkout (default: cwd)")
    args = parser.parse_args()
    root = args.morphmimic.expanduser().resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault("MUJOCO_GL", "egl")

    import mujoco
    from mjlab.scene import Scene

    from deploy.sim2sim.export_assets import check_fk, check_same_model, write_scene_xml
    from deploy.sim2sim.obs import Robot
    from morphmimic.env.env_cfg import morphmimic_env_cfg

    cfg = morphmimic_env_cfg("x2", subset_yaml="", num_envs=1, eval=True)
    scene = Scene(cfg.scene, device="cpu")
    trained = scene.spec.compile()
    cfg.sim.mujoco.apply(trained)  # what mjlab's Simulation does to the compiled model
    env = SimpleNamespace(scene=scene, sim=SimpleNamespace(mj_model=trained))

    out = args.out.expanduser().resolve()
    with tempfile.TemporaryDirectory() as tmp:
        written = write_scene_xml(env, "x2", Path(tmp))
        loaded = mujoco.MjModel.from_xml_path(str(written))
        bad = check_same_model(trained, loaded)
        if bad:
            raise SystemExit(f"the written scene differs from the trained model in: {bad}")
        err = check_fk(loaded, Robot.load("x2"))
        if err > 1e-5:
            raise SystemExit(f"anchor FK of robots/x2.json does not match MuJoCo ({err:.2e})")
        out.mkdir(parents=True, exist_ok=True)
        if (out / "meshes").exists():
            shutil.rmtree(out / "meshes")
        shutil.copytree(Path(tmp) / "meshes" / "x2", out / "meshes")
        xml = written.read_text().replace('meshdir="meshes/x2"', 'meshdir="meshes"')
        (out / "scene.xml").write_text(xml)
    check = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    bad = check_same_model(trained, check)
    if bad:
        raise SystemExit(f"{out / 'scene.xml'} differs from the trained model in: {bad}")

    from morphmimic.robots import get_robot

    child = get_robot("x2").entity_cfg_fn().spec_fn()
    source = Path(child.modelfiledir) / Path(child.modelfiledir).joinpath("x2_ultra.xml").name
    digest = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else "?"
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"[export] {out / 'scene.xml'}: same model as training; anchor FK error {err:.2e}")
    print(f"[export] source mjcf {source.relative_to(root) if source.is_relative_to(root) else source}  sha256 {digest}")
    print(f"[export] morphmimic commit {commit}; timestep {trained.opt.timestep}, nu {trained.nu}, njnt {trained.njnt}")


if __name__ == "__main__":
    main()
