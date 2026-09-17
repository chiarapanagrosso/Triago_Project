cmake_minimum_required(VERSION 3.8)
project(haption_interface)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies (Auto-generated)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(TIRPC REQUIRED libtirpc)
include_directories(${TIRPC_INCLUDE_DIRS})

# 1. Point to your header file
include_directories(include/haption_interface)

# ==============================================================================
# 2. Add the executables
# ==============================================================================
# Original Node
add_executable(virtuose_server_node src/virtuose_server_node.cpp)
target_include_directories(virtuose_server_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# [NEW] VIRTMECH Node
add_executable(virtuose_server_node_VIRTMECH src/virtuose_server_node_VIRTMECH.cpp)
target_include_directories(virtuose_server_node_VIRTMECH PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# [NEW] Config-based Node (Triago base_footprint aligned)
add_executable(virtuose_server_node_config src/virtuose_server_node_config.cpp)
target_include_directories(virtuose_server_node_config PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# ==============================================================================
# 3. Link the C++ executables to ROS 2
# ==============================================================================
# Original Node
ament_target_dependencies(virtuose_server_node
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
)

# [NEW] VIRTMECH Node
ament_target_dependencies(virtuose_server_node_VIRTMECH
  rclcpp
  geometry_msgs
  sensor_msgs
)

# [NEW] Config-based Node
ament_target_dependencies(virtuose_server_node_config
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
)

# ==============================================================================
# 4. Link the Virtuose shared library (.so file) AND the TIRPC library
# ==============================================================================
# Original Node
target_link_libraries(virtuose_server_node 
  ${CMAKE_CURRENT_SOURCE_DIR}/lib/libVirtuoseAPI.so 
  ${TIRPC_LIBRARIES}
)

# [NEW] VIRTMECH Node
target_link_libraries(virtuose_server_node_VIRTMECH 
  ${CMAKE_CURRENT_SOURCE_DIR}/lib/libVirtuoseAPI.so 
  ${TIRPC_LIBRARIES}
)

# [NEW] Config-based Node
target_link_libraries(virtuose_server_node_config 
  ${CMAKE_CURRENT_SOURCE_DIR}/lib/libVirtuoseAPI.so 
  ${TIRPC_LIBRARIES}
)

# ==============================================================================
# 5. Install the executables so 'ros2 run' can find them
# ==============================================================================
install(TARGETS 
  virtuose_server_node
  virtuose_server_node_VIRTMECH
  virtuose_server_node_config
  DESTINATION lib/${PROJECT_NAME})

# 6. Install the include directory
install(DIRECTORY include/
  DESTINATION include)

# Install the shared library into the ROS 2 environment
install(FILES lib/libVirtuoseAPI.so
  DESTINATION lib
)

# Preserve the standard ROS 2 package layout.  Keeping the directory names is
# required by FindPackageShare(...)/config and by `ros2 launch` discovery.
install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

# ==============================================================================
# 7. Install Python scripts
# ==============================================================================
install(PROGRAMS
  scripts/haption_plotter.py
  scripts/haption_force_gui.py
  scripts/haption_workspace_mapper.py
  scripts/haption_bridge_VIRTMECH.py # [NEW] Added to scripts list
  scripts/virtmech_gui.py
  scripts/workspace_debug_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
