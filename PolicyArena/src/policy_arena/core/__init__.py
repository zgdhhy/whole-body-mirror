"""Shared, policy-free building blocks of Policy Arena.

Model side:
  robot        MJCF + robot.yaml -> physics model, joint / actuator bookkeeping, variants
  motion       clip files (npz / pkl / csv), resampling, motion sources (directories, lazy + LRU cache)
  reference    a clip mapped onto a robot at a fixed rate, with forward kinematics (RefTrack)
  stage        actors side by side, motion sources, clip selection, the shared clock, layout
  clock        pacing a stage against wall time (pause, speed, single steps)
  display      one kinematic display model of every actor (and reference ghost) on a stage
  diagnostics  contacts, joint-range and penetration checks
  math_utils   quaternion helpers (wxyz)

Front-end side (``core.ui``):
  viewer       native MuJoCo window for any stage (keys, overlay thread, camera)
  scene        viser scene of a stage (world, display streaming, follow, best view)
  panels       PIL overlay panels for the native window
  filepicker   desktop dialog / in-browser file browser

The policy arena (``policy_arena.arena`` and friends) and the motion replay (``policy_arena.replay``) build on this
package; nothing here imports either of them.
"""
