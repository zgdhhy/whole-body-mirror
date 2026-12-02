"""policy_arena.split's dataclasses <-> the x2u_msgs Show messages.

float64[] / int32[] fields are filled with array.array (rosidl assigns it as is; a list or bytes is checked element by
element) and read back with np.frombuffer: the values cross the network bit for bit.
"""

from __future__ import annotations

from array import array

import numpy as np
from policy_arena.split import Actuation, Command, RobotState
from x2u_msgs.msg import ShowCommand, ShowRobotState
from x2u_msgs.srv import ShowConnect

STATE = ("joint_pos", "joint_vel", "root_quat", "root_ang_vel_b", "root_pos", "root_lin_vel_w")
PD = ("kp", "kd", "gear", "ctrl_lo", "ctrl_hi")


def f64(a) -> array:
    return array("d", np.ascontiguousarray(a, dtype=np.float64).tobytes())


def i32(a) -> array:
    return array("i", np.ascontiguousarray(a, dtype=np.int32).tobytes())


def arr(seq, dtype=np.float64) -> np.ndarray:
    return np.frombuffer(seq, dtype=dtype).copy() if len(seq) else np.zeros(0, dtype)


def state_to_msg(s: RobotState) -> ShowRobotState:
    m = ShowRobotState(session=s.session, tick=s.tick, seq=s.seq, reset_id=s.reset_id, stepped=s.stepped,
                       paused=s.paused)
    for k in STATE:
        setattr(m, k, f64(getattr(s, k)))
    return m


def msg_to_state(m: ShowRobotState) -> RobotState:
    return RobotState(m.seq, m.stepped, *(arr(getattr(m, k)) for k in STATE), reset_id=m.reset_id, tick=m.tick,
                      session=m.session, paused=m.paused)


def command_to_msg(c: Command) -> ShowCommand:
    m = ShowCommand(session=c.session, tick=max(c.tick, 0), seq=c.seq, has_target=c.target is not None,
                    has_reset=c.reset is not None, reset_id=c.reset_id)
    if c.target is not None:
        m.target = f64(c.target)
    if c.reset is not None:
        for k in STATE:
            setattr(m, k, f64(getattr(c.reset, k)))
    return m


def msg_to_command(m: ShowCommand) -> Command:
    reset = RobotState(-1, False, *(arr(getattr(m, k)) for k in STATE)) if m.has_reset else None
    return Command(m.seq, arr(m.target) if m.has_target else None, reset, m.reset_id, m.tick, m.session)


def actuation_to_request(a: Actuation) -> ShowConnect.Request:
    r = ShowConnect.Request(robot=a.robot, fingerprint=a.fingerprint, control=a.control, decimation=a.decimation)
    r.actuators, r.qadr, r.dadr = i32(a.actuators), i32(a.qadr), i32(a.dadr)
    for k in PD:
        if getattr(a, k) is not None:
            setattr(r, k, f64(getattr(a, k)))
    return r


def request_to_actuation(r: ShowConnect.Request) -> Actuation:
    pd = r.control == "pd"
    return Actuation(r.robot, r.fingerprint, r.control, r.decimation, *(arr(getattr(r, k), np.int32).astype(np.int64)
                                                                          for k in ("actuators", "qadr", "dadr")),
                     *(arr(getattr(r, k)) if pd else None for k in PD))
