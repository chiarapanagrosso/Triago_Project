cmake_minimum_required(VERSION 3.8)
project(triago_perception)

# Default to C++14 or C++17 based on the ROS2 distribution
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Find ROS2 packages
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_sensor_msgs REQUIRED)
find_package(triago_perception_msgs REQUIRED)

# 2. Find Point Cloud Library (System-level dependency)
find_package(PCL REQUIRED)

# 3. Add executable and include directories
add_executable(tabletop_perception_node src/tabletop_perception_node.cpp)

target_include_directories(tabletop_perception_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)

# 4. Link ROS2 dependencies
ament_target_dependencies(tabletop_perception_node
  rclcpp
  sensor_msgs
  visualization_msgs
  geometry_msgs
  std_msgs
  pcl_conversions
  tf2_ros
  tf2_sensor_msgs
  triago_perception_msgs
)

# 5. Link PCL compiled libraries
target_link_libraries(tabletop_perception_node ${PCL_LIBRARIES})

# 6. Install rules for ROS2 execution
install(TARGETS
  tabletop_perception_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# 7. Install Python module (importable by other packages as `from triago_perception.sdf_world_parser import ...`)
ament_python_install_package(${PROJECT_NAME})

# 8. Install Python scripts (executable nodes)
install(PROGRAMS
  scripts/perception_diagnostics_plotter.py
  scripts/target_pose_stability_plotter.py
  scripts/perception_groundtruth_plotter.py
  scripts/perception_convergence_plotter.py
  scripts/gazebo_groundtruth_obstacles.py
  DESTINATION lib/${PROJECT_NAME}
)

# 9. Unit tests for shared perception types and conversion conventions.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_geometry_conventions
    test/test_geometry_conventions.cpp
  )
  target_include_directories(test_geometry_conventions PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
  )
  target_link_libraries(test_geometry_conventions ${PCL_LIBRARIES})
endif()

ament_package()
