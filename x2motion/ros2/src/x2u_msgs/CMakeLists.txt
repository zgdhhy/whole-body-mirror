cmake_minimum_required(VERSION 3.8)
project(x2u_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME} "msg/ReferenceFrame.msg" "msg/ShowRobotState.msg" "msg/ShowCommand.msg"
  "msg/ShowView.msg" "msg/ShowCamera.msg" "srv/ShowConnect.srv" "srv/ShowPage.srv" "srv/CalibFiles.srv"
  DEPENDENCIES std_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
