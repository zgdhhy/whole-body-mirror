# The answer to a ShowRobotState: the compute end -> the sim end (policy_arena/split.py Command).
std_msgs/Header header
uint64 session
uint64 tick                 # the state it answers
int64 seq
bool has_target             # false: no physics this step (the robot lies fallen, the policy idles)
float64[] target            # joint targets of one control step (policy joint order), rad
# Simulation only: put the world into this state first (as Robot.write_state), once per reset_id. A real robot has
# no teleport: there it would become "stand still" / "damp".
bool has_reset
uint64 reset_id
float64[] joint_pos
float64[] joint_vel
float64[] root_quat
float64[] root_ang_vel_b
float64[] root_pos
float64[] root_lin_vel_w
