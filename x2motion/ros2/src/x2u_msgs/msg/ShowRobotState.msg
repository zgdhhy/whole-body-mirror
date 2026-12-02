# The robot after a control step: the sim end (a stand-in for the robot) -> the compute end, 50 Hz
# (policy_arena/split.py RobotState). Arrays in the robot's joint order, float64 as simulated. Without a robot
# (before the first connect) the arrays are empty.
std_msgs/Header header
uint64 session              # the connection it runs under (ShowConnect); 0: none, the compute end has to connect
uint64 tick                 # the sim end's control step; the command answering it carries it
int64 seq                   # the last command applied (-1: none)
uint64 reset_id             # the last reset applied (0: none)
bool stepped                # the physics ran in the last step
bool paused                 # the sim end is paused: no command expected (heartbeat)
float64[] joint_pos         # rad
float64[] joint_vel         # rad/s
float64[] root_quat         # wxyz (a robot: the IMU)
float64[] root_ang_vel_b    # rad/s in the base frame (a robot: the IMU)
float64[] root_pos          # m, simulation only (a robot: state estimation)
float64[] root_lin_vel_w    # m/s, simulation only (a robot: state estimation)
