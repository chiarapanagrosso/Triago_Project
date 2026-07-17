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
find_package(Python3 REQUIRED COMPONENTS Interpreter)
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

# 3. Generate and compile the corrected tabletop-perception source.
#
# The source transformation keeps one authoritative object OBB. Strongly
# rectangular upper footprints use a convex-hull minimum-area rectangle for
# physical edge yaw; circular/irregular/sparse footprints retain the PCA
# fallback. Orientation and dimensions are updated as one tuple, full denoised
# extents replace percentile underfitting, and tracking cannot smooth a box
# below the current observation.
set(TABLETOP_PERCEPTION_GENERATED_DIR
  ${CMAKE_CURRENT_BINARY_DIR}/generated
)
set(TABLETOP_PERCEPTION_GENERATED_SOURCE
  ${TABLETOP_PERCEPTION_GENERATED_DIR}/tabletop_perception_node.cpp
)
add_custom_command(
  OUTPUT ${TABLETOP_PERCEPTION_GENERATED_SOURCE}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${TABLETOP_PERCEPTION_GENERATED_DIR}
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/triago_perception/cpp_geometry_patch.py
    --input ${CMAKE_CURRENT_SOURCE_DIR}/src/tabletop_perception_node.cpp
    --output ${TABLETOP_PERCEPTION_GENERATED_SOURCE}
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tabletop_perception_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/triago_perception/cpp_geometry_patch.py
  COMMENT "Generating tabletop_perception_node with hybrid edge-aligned object OBBs"
  VERBATIM
)

add_executable(tabletop_perception_node
  ${TABLETOP_PERCEPTION_GENERATED_SOURCE}
)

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

# 7. Install Python modules. The pure modules contain no ROS-node startup side
# effects, so runtime adapters and unit tests share the same implementation.
ament_python_install_package(${PROJECT_NAME})

# 8. Install Python scripts (executable nodes).
install(PROGRAMS
  scripts/perception_diagnostics_plotter.py
  scripts/perception_shape_debug_plotter.py
  scripts/target_pose_stability_plotter.py
  scripts/perception_groundtruth_plotter.py
  scripts/perception_convergence_plotter.py
  scripts/gazebo_groundtruth_obstacles.py
  scripts/table_footprint_adapter.py
  scripts/scene_contract_adapter.py
  DESTINATION lib/${PROJECT_NAME}
)

# Keep the existing classifier implementation as an importable sibling runtime
# module. The public wrapper adds exact-stamp synchronization before calling the
# single classifier implementation. Source OBB correction is performed in C++.
install(PROGRAMS
  scripts/object_shape_adapter.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME object_shape_adapter_base.py
)

# Preserve the public executable name used by perception.launch.py.
install(PROGRAMS
  scripts/object_shape_adapter_synchronized.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME object_shape_adapter.py
)

# 9. Unit tests for shared perception types, conversions, convergence, support
# geometry, source OBB patching, primitive recognition and synchronization.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)

  ament_add_gtest(test_geometry_conventions
    test/test_geometry_conventions.cpp
  )
  target_include_directories(test_geometry_conventions PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
  )
  target_link_libraries(test_geometry_conventions ${PCL_LIBRARIES})

  # Pure Python helpers contain no ROS-node startup side effects. Adding the
  # source package root to PYTHONPATH lets pytest exercise them directly.
  ament_add_pytest_test(test_scene_contract
    test/test_scene_contract.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_table_footprint
    test/test_table_footprint.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_table_components
    test/test_table_components.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_object_geometry
    test/test_object_geometry.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_debug_plotting
    test/test_debug_plotting.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_cpp_geometry_patch
    test/test_cpp_geometry_patch.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_primitive_shapes
    test/test_primitive_shapes.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  ament_add_pytest_test(test_shape_synchronization
    test/test_shape_synchronization.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

ament_package()
