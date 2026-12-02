"""Live show: x2motion's real-time retargeting driving a tracking policy, in the browser.

  bridge   the child process in x2motion's environment (camera -> perception -> IK -> frames) and the wire protocol
  link     the arena's end of the bridge: process, socket, health
  session  the live reference: jitter buffer, lookahead delay, stand, entry blends, falls
  stage    ShowStage: one policy agent tracking the session's reference in real time
  web      browser front end (viser scene, camera image, controls)
  cli      ``arena show`` / ``python -m policy_arena.show``
"""
