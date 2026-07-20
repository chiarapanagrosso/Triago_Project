cmake_minimum_required(VERSION 3.8)
project(triago_perception)

if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_sensor_msgs REQUIRED)
find_package(triago_perception_msgs REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters segmentation)

add_executable(tabletop_perception_node src/tabletop_perception_node.cpp)
target_include_directories(tabletop_perception_node PUBLIC ${PCL_INCLUDE_DIRS})
ament_target_dependencies(tabletop_perception_node
  rclcpp
  sensor_msgs
  visualization_msgs
  std_msgs
  pcl_conversions
  tf2_ros
  tf2_sensor_msgs
  triago_perception_msgs
)
target_link_libraries(tabletop_perception_node ${PCL_LIBRARIES})

install(TARGETS tabletop_perception_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE
)

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS
  scripts/primitive_classifier.py
  scripts/world_explorer.py
  scripts/perception_shape_debug_plotter.py
  scripts/world_exploration_debug_plotter.py
  scripts/gazebo_groundtruth_obstacles.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)

  foreach(test_name
      test_head_motion_geometry
      test_primitive_shapes
      test_shape_synchronization
      test_table_explorer
      test_world_snapshot_markers)
    ament_add_pytest_test(${test_name}
      test/${test_name}.py
      APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
    )
  endforeach()
endif()

ament_package()
