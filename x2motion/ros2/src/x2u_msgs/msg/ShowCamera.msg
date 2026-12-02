# The compute end's newest camera image for the page, as the bridge has it (policy_arena/show/link.py
# BridgeProcess.camera: CAMERA_HEAD + meta JSON + JPEG, 640 wide, the person's overlay drawn in).
std_msgs/Header header
uint64 id                   # numbers the images
uint8[] data
