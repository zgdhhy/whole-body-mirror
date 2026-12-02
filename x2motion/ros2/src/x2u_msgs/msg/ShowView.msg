# What the page on the sim end draws besides the robot: the compute end -> the sim end, every control step
# (policy_arena/show/remote.py). The robot itself is the sim end's.
std_msgs/Header header
uint64 session              # the compute end's connection (0: not connected)
float64 time                # the show's clock, s
bool ghost                  # draw the reference (the person's retargeted pose)
float64[] ghost_qpos        # the reference pose in the robot's qpos layout (empty: none)
float64[] ghost_shift       # display-only (x, y) shift of the reference (empty: none)
float64[] mark              # the person's root on the floor (x, y, z) with root translation (empty: not drawn)
int64 resets                # the session's resets (the mark's trail starts over); -1: no session
