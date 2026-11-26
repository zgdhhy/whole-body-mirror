"""Wall game ("墙来了") on the live show: walls with a pose-shaped hole come at the robot the player drives.

  silhouette  the robot's outline on the wall: convex link outlines projected and rasterized, dilation, images
  holes       the hole library: one folder per level
  game        Game (walls, scoring) and Capture (record poses, pick, save as holes)
  stage       PlayStage: the show's live tracking + the game and the capture
  scene       the wall in the browser scene
  web         the page (camera, scene, wall view, game and capture panels, camera recording)
  cli         ``arena play`` / ``python -m policy_arena.play``
"""
