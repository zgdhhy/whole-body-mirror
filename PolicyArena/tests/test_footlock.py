"""M4 foot lock and balance (show/footlock.py) on the AgiBot X2 Ultra package: the COM placed over the feet by the
pelvis shift (the legs' depth error), the lift gate (the weight over the standing foot before a foot lifts), the swing
gain, the landing back home, the stance kept feasible, lock settling (settle) and squaring (square)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.show.footlock import FootLock, FootLockCfg
from policy_arena.show.session import Pose, ShowSession

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
DT = 0.02
pytestmark = pytest.mark.skipif(not (X2 / "robot.yaml").exists(), reason="X2 Ultra package not present")


@pytest.fixture(scope="module")
def x2():
    robot = Robot(load_robot_spec(X2))
    return robot, ShowSession._stand_pose(SimpleNamespace(robot=robot))


def _pose(stand: Pose, q=None, root=None) -> Pose:
    z = np.zeros(3)
    q = stand.joint_pos.copy() if q is None else q
    return Pose(stand.root_pos.copy() if root is None else root, stand.root_quat.copy(), q, np.zeros_like(q), z,
                z.copy())


def _com_feet(lock: FootLock, pose: Pose):
    lock._set(pose.root_pos, pose.root_quat, pose.joint_pos)
    mujoco.mj_comPos(lock.m, lock.d)
    return lock.d.subtree_com[lock.robot.root_body_id].copy(), lock.d.xpos[lock.feet].copy()


def _pelvis_ahead(lock: FootLock, stand: Pose, ahead: float) -> Pose:
    """The stand with the pelvis ``ahead`` m forward of its feet (legs re-solved): the monocular depth error, a person
    seen with bent knees and the shins leaning forward."""
    feet, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    root = stand.root_pos + np.array([ahead, 0.0, 0.0])
    q = stand.joint_pos.copy()
    for s in range(2):
        q, _ = lock._solve_leg(s, root, stand.root_quat, q, feet[s], quat[s])
    return _pose(stand, q, root)


@pytest.mark.parametrize("ahead", [-0.05, 0.08, 0.15])
def test_balance_moves_the_com_over_the_feet_without_turning_the_body(x2, ahead):
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg())
    pose = _pelvis_ahead(lock, stand, ahead)
    com, feet = _com_feet(lock, pose)
    assert abs(com[0] - feet[:, 0].mean() - (0.031 + 0.9 * ahead)) < 0.03  # the input's COM is off with the pelvis
    for _ in range(round(4 / DT)):
        out = lock(pose)
    assert lock.locked == (True, True) and lock.phase == "double"
    com, feet = _com_feet(lock, out)
    assert abs(com[0] - feet[:, 0].mean() - 0.031) < 0.005  # where the stand has it
    assert abs(com[1] - feet[:, 1].mean()) < 0.005  # centred sideways
    assert np.allclose(out.root_quat, pose.root_quat, atol=1e-6)  # within the shift's reach: no tilt
    assert lock.stats["ik_err_mm"] < 2.0


def _foot_up(robot, stand: Pose, side: int, hip: float = 0.6, knee: float = 0.9) -> Pose:
    q = stand.joint_pos.copy()
    sd = ("left", "right")[side]
    q[robot.joint_names.index(f"{sd}_hip_pitch_joint")] -= hip
    q[robot.joint_names.index(f"{sd}_knee_joint")] += knee
    return _pose(stand, q)


def test_gate_holds_a_lifting_foot_until_the_com_is_over_the_other(x2):
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=0.0))
    for _ in range(round(2 / DT)):
        lock(_pose(stand))
    up = _foot_up(robot, stand, 1)  # the right foot lifts, the weight not moved (as the monocular reference)
    phases, outs = [], []
    for _ in range(round(1.5 / DT)):
        outs.append(lock(up))
        phases.append(lock.phase)
    assert phases[0] == "gate" and "single" in phases
    k = phases.index("single")
    assert 0.1 <= k * DT <= lock.cfg.gate_max_s + DT  # held down for the shift (and its hold), not for ever
    com, feet = _com_feet(lock, outs[k - 1])
    assert feet[1, 2] - lock.floor_z < 0.03  # still down while gated (the tilt over the left leg lifts it a little)
    assert np.linalg.norm(com[:2] - (feet[0, :2] + [0.031, 0.0])) < lock.cfg.gate_tol + 0.005  # COM over the left
    assert lock.stats["gates"] == 1 and lock.stats["gate_timeouts"] == 0
    com, feet = _com_feet(lock, outs[-1])
    assert lock.locked == (True, False)
    assert np.linalg.norm(com[:2] - (feet[0, :2] + [0.031, 0.0])) < 0.02  # kept over the standing foot
    assert np.linalg.norm(feet[0] - lock.feet_state[0].lock_pos) < 0.005  # the standing foot stays on its lock
    assert abs(lock.roll_deg) > 2.0  # leaning over the standing leg


def test_swing_gain_scales_the_free_hip_flexion(x2):
    robot, stand = x2
    h = robot.joint_names.index("right_hip_pitch_joint")
    out = {}
    for gain in (1.0, 1.3):
        lock = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=0.0, swing_gain=gain, retract_h=0.0))
        for _ in range(round(2 / DT)):
            lock(_pose(stand))
        up = _foot_up(robot, stand, 1, hip=0.8, knee=0.3)
        for _ in range(round(1.5 / DT)):
            o = lock(up)
        assert lock.phase == "single"
        hip0 = lock.feet_state[1].hip0  # where it was released
        out[gain] = (hip0 - o.joint_pos[h], hip0 - up.joint_pos[h])  # flexion beyond it: output, reference
    assert out[1.0][0] == pytest.approx(out[1.0][1], abs=1e-6)  # gain 1: the reference's hip
    assert out[1.3][0] / out[1.3][1] == pytest.approx(1.3, abs=0.01)


def test_a_foot_coming_down_lands_back_home(x2):
    """A raised foot that comes down 12 cm ahead of where it stood (a kick's return, the monocular depth) is drawn
    back home below ``retract_h`` and locks there: the robot keeps its stance."""
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=0.0, swing_gain=1.0))
    for _ in range(round(2 / DT)):
        lock(_pose(stand))
    home = lock.feet_state[1].lock_pos.copy()
    for _ in range(round(1.0 / DT)):
        lock(_foot_up(robot, stand, 1))
    feet, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    for z in np.linspace(0.10, 0.0, 15).tolist() + [0.0] * 30:  # down, 12 cm ahead
        q, _ = lock._solve_leg(1, stand.root_pos, stand.root_quat, stand.joint_pos, feet[1] + [0.12, 0.0, z], quat[1])
        out = lock(_pose(stand, q))
        if lock.phase == "single":
            f, _ = lock._fk(out.root_pos, out.root_quat, out.joint_pos)
            h = f[1, 2] - lock.floor_z
            if h < lock.cfg.retract_h:  # drawn back toward home, over it from retract_low_h down
                k = max(h - lock.cfg.retract_low_h, 0.0) / (lock.cfg.retract_h - lock.cfg.retract_low_h)
                assert np.linalg.norm(f[1, :2] - home[:2]) < 0.12 * k + 0.015
    assert lock.locked == (True, True) and lock.phase == "double"  # landed and stays down (no slide, no new lift)
    assert np.linalg.norm(lock.feet_state[1].lock_pos[:2] - home[:2]) < 0.03  # home (settle creeps toward the raw)


def test_stance_is_kept_feasible(x2):
    """Two feet locked 45 cm apart and 25 cm staggered (locked in passing): the later one eases into the stance the
    legs can hold."""
    robot, stand = x2
    cfg = FootLockCfg(min_knee_deg=0.0, square=False, settle=False, balance=False)
    lock = FootLock(robot, DT, stand, cfg)
    feet, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    q, _ = lock._solve_leg(1, stand.root_pos, stand.root_quat, stand.joint_pos, feet[1] + [0.25, -0.18, 0.0], quat[1])
    wide = _pose(stand, q)
    for _ in range(round(3 / DT)):
        lock(wide)
    assert lock.locked == (True, True)
    rel = lock.feet_state[1].lock_pos[:2] - lock.feet_state[0].lock_pos[:2]
    assert rel[0] <= cfg.stance_max_stagger + 1e-3 and -rel[1] <= cfg.stance_max_width + 1e-3


def test_a_squats_rising_foot_does_not_lift(x2):
    """The image shows both feet planted and the 3D foot rises slowly by 5 cm (a squat's monocular foot): no gate,
    no release."""
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=0.0))
    for _ in range(round(2 / DT)):
        lock(_pose(stand), (1.0, 1.0))
    feet, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    for z in np.linspace(0.0, 0.05, 100):  # 5 cm in 2 s
        q, _ = lock._solve_leg(1, stand.root_pos, stand.root_quat, stand.joint_pos, feet[1] + [0.0, 0.0, z], quat[1])
        lock(_pose(stand, q), (1.0, 1.0))
        assert lock.locked == (True, True) and lock.phase == "double"


def _staggered(robot, lock: FootLock, stand: Pose, ahead: float) -> Pose:
    """The stand with the right foot ``ahead`` m forward on the floor (the leg re-solved)."""
    pos, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    q, _ = lock._solve_leg(1, stand.root_pos, stand.root_quat, stand.joint_pos, pos[1] + [ahead, 0, 0], quat[1])
    return _pose(stand, q)


def _feet_gap(lock: FootLock, pose: Pose) -> float:
    pos, _ = lock._fk(pose.root_pos, pose.root_quat, pose.joint_pos)
    return float(pos[1, 0] - pos[0, 0])  # right minus left, along the heading (+x)


def test_settle_moves_a_lock_made_in_passing(x2):
    """Both feet lock while the right one is 8 cm forward (the person still settling), then the raw right foot stands
    level: the lock creeps there instead of holding the stale stance; without settle it stays."""
    robot, stand = x2
    for settle in (False, True):
        lock = FootLock(robot, DT, stand, FootLockCfg(settle=settle, square=False, balance=False, min_knee_deg=0.0))
        passing = _staggered(robot, lock, stand, 0.08)
        for _ in range(10):
            lock(passing)
        assert lock.locked == (True, True)
        out = [lock(stand) for _ in range(200)]  # 4 s standing level (well within the release distances)
        assert lock.locked == (True, True)
        gap = _feet_gap(lock, out[-1])
        if settle:
            assert abs(gap) < 0.015
        else:
            assert abs(gap - 0.08) < 0.01


@pytest.mark.parametrize("square,ahead,kept", [(False, 0.07, True), (True, 0.07, False)])
def test_square_aligns_small_staggers_only(x2, square, ahead, kept):
    robot, stand = x2
    cfg = FootLockCfg(square=square, settle=False, balance=False, min_knee_deg=0.0)
    lock = FootLock(robot, DT, stand, cfg)
    pose = _staggered(robot, lock, stand, ahead)
    assert abs(_feet_gap(lock, pose) - ahead) < 0.005
    out = [lock(pose) for _ in range(300)]  # 6 s standing (square_tau_s 1.5 s)
    assert lock.locked == (True, True)
    gap = _feet_gap(lock, out[-1])
    if kept:  # off: as the person stands
        assert abs(gap - ahead) < 0.01
    else:  # squared: side by side, the pelvis where it was (the legs reach)
        assert abs(gap) < 0.01
        assert np.linalg.norm(out[-1].root_pos[:2] - out[3].root_pos[:2]) < 0.005
        assert lock.stagger_cm is not None and abs(lock.stagger_cm) < 1.0


def test_reset_forgets_homes(x2):
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg())
    for _ in range(50):
        lock(_pose(stand))
    for _ in range(50):
        lock(_foot_up(robot, stand, 1))
    assert lock.feet_state[1].home is not None
    lock.reset()
    assert all(f.home is None and not f.locked for f in lock.feet_state)
    assert not np.any(lock.sway) and not np.any(lock.tilt) and not math.isfinite(lock.gate_err)


@pytest.mark.parametrize("knee", [0.0, 1.0, 5.0, 10.0, 25.0, 50.0])
def test_bent_stand_keeps_the_feet_flat_on_the_floor_and_the_com(x2, knee):
    """The stand with its knees at ``min_knee_deg``: hip and ankle pitch re-chosen, the feet flat on the floor where
    the stand's are (floor height, orientation), the COM as far ahead of the ankles, the pelvis upright."""
    robot, stand = x2
    bent = ShowSession._stand_pose(SimpleNamespace(robot=robot), knee) if knee else stand
    lock = FootLock(robot, DT, stand, FootLockCfg())
    knees = [robot.joint_names.index(f"{s}_knee_joint") for s in ("left", "right")]
    soft = robot.soft_joint_range[knees[0], 0]  # 6.9 deg: straighter settings are clamped there, not dropped
    if knee:
        assert np.allclose(bent.joint_pos[knees], max(math.radians(knee), soft))
        assert np.all(bent.joint_pos >= robot.soft_joint_range[:, 0] - 1e-9)
        assert np.all(bent.joint_pos <= robot.soft_joint_range[:, 1] + 1e-9)
    else:
        assert np.isclose(bent.joint_pos[knees[0]], 0.669, atol=1e-3)  # the robot's own stand
    assert np.allclose(bent.root_quat, stand.root_quat)
    com0, feet0 = _com_feet(lock, stand)
    com, feet = _com_feet(lock, bent)
    assert abs((com[0] - feet[:, 0].mean()) - (com0[0] - feet0[:, 0].mean())) < 1e-4
    assert np.allclose(feet[:, 2], feet0[:, 2], atol=2e-3)  # on the same floor
    _, quat0 = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    _, quat = lock._fk(bent.root_pos, bent.root_quat, bent.joint_pos)
    assert all(abs(abs(float(a @ b)) - 1) < 1e-8 for a, b in zip(quat, quat0))  # the same (flat) orientation
    others = [i for i, n in enumerate(robot.joint_names) if not any(k in n for k in ("hip_pitch", "knee", "ankle_pitch"))]
    assert np.allclose(bent.joint_pos[others], stand.joint_pos[others])
    straighter = knee < 38.0
    assert (bent.root_pos[2] > stand.root_pos[2]) == straighter or knee == 0.0


def _knees_at(lock: FootLock, stand: Pose, deg: float) -> Pose:
    """The stand with the pelvis lowered until the knees bend ``deg`` (feet kept): a person seen bent-kneed."""
    feet, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    lo, hi = 0.0, 0.3
    for _ in range(30):
        dz = (lo + hi) / 2
        root = stand.root_pos - np.array([0.0, 0.0, dz])
        q = stand.joint_pos.copy()
        for s in range(2):
            q, _ = lock._solve_leg(s, root, stand.root_quat, q, feet[s], quat[s])
        knee = math.degrees(min(q[k] for k in lock.knees))
        lo, hi = (dz, hi) if knee < deg else (lo, dz)
    return _pose(stand, q, root)


def test_straighten_takes_out_the_knees_monocular_bias(x2):
    """A person standing straight is seen with the knees ~42 deg bent: the robot stands at ``min_knee_deg``; a squat
    keeps what it bends beyond that (seen 80: 20 + 38)."""
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=20.0, balance=False))
    knee = lambda out: math.degrees(min(out.joint_pos[k] for k in lock.knees))  # noqa: E731
    seen = _knees_at(lock, stand, 42.0)
    for _ in range(round(3 / DT)):
        out = lock(seen)
    assert abs(knee(out) - 20.0) < 2.0 and lock.drop < 0  # the pelvis raised
    squat = _knees_at(lock, stand, 80.0)
    for _ in range(round(3 / DT)):
        out = lock(squat)
    assert abs(knee(out) - 58.0) < 4.0
    off = FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=20.0, balance=False, straighten=False))
    for _ in range(round(3 / DT)):
        out = off(seen)
    assert knee(out) > 38.0  # without it the bias stays
