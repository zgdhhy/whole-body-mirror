"""Motion replay: robots posed from reference clips, side by side, without a policy.

Built only on ``policy_arena.core`` (it never imports the policy arena):
  puppet   a robot posed frame by frame from a clip, with per-frame checks (joint ranges, penetration)
  stage    ReplayStage: robots, motion sources, clock and seeking
  native   native MuJoCo window
  web      browser front end (viser scene + controls)
  cli      ``arena replay`` / ``python -m policy_arena.replay``
"""
