# X2 Ultra reference frame (x2motion docs/contracts/reference_frame.md). Published at 50 Hz.
std_msgs/Header header      # stamp: time the pose corresponds to; frame_id: "x2u_world"
uint64 seq                  # monotonic; gaps mean dropped frames
bool valid                  # false: tracking lost, pose held at the last valid one, velocities 0
string[] joint_names        # 29 X2 Ultra joints, training-model order
float64[] joint_pos         # rad
float64[] joint_vel         # rad/s
float64[3] root_pos_w       # m; xy = 0 (no translation follow), z = pelvis height
float64[4] root_quat_w      # wxyz, w >= 0; gravity aligned, heading zeroed at session start
float64[3] root_lin_vel_w   # m/s
float64[3] root_ang_vel_w   # rad/s
