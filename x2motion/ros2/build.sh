#!/usr/bin/env bash
# Build the x2u_msgs interface package and x2u_show (the show's compute end and sim end). rosidl breaks on
# non-ASCII build paths (桌面), so build/install live under ~/.cache/x2u/ros2.
# Afterwards: source ~/.cache/x2u/ros2/install/setup.bash
set -eo pipefail  # ROS setup scripts reference unset variables
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
OUT="${X2U_ROS2_OUT:-$HOME/.cache/x2u/ros2}"
# a build from another checkout path (the checkout moved or was renamed): cmake refuses it, start over
CACHE="$OUT/build/x2u_msgs/CMakeCache.txt"
if [ -f "$CACHE" ] && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD/src/x2u_msgs" "$CACHE"; then
  echo "build in $OUT/build is from another checkout: removing it"
  rm -rf "$OUT/build"
fi
colcon build --base-paths src --packages-select x2u_msgs x2u_show \
  --build-base "$OUT/build" --install-base "$OUT/install"
# the checkout this build is from: launch_env.x2u_python's default (<x2motion>/.venv-live/bin/python)
(cd .. && pwd) > "$OUT/install/x2u_show/share/x2u_show/x2motion_root"
echo "source $OUT/install/setup.bash"
