cmake_minimum_required(VERSION 3.8)
project(triago_perception)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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
find_package(PCL REQUIRED)

# Generate and compile the corrected tabletop-perception source.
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

target_link_libraries(tabletop_perception_node ${PCL_LIBRARIES})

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

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  scripts/perception_diagnostics_plotter.py
  scripts/perception_shape_debug_plotter.py
  scripts/target_pose_stability_plotter.py
  scripts/perception_groundtruth_plotter.py
  scripts/perception_convergence_plotter.py
  scripts/world_exploration_debug_plotter.py
  scripts/gazebo_groundtruth_obstacles.py
  scripts/table_footprint_adapter.py
  scripts/scene_contract_adapter.py
  scripts/world_explorer.py
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/object_shape_adapter.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME object_shape_adapter_base.py
)

install(PROGRAMS
  scripts/object_shape_adapter_synchronized.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME object_shape_adapter.py
)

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

  # Verify optical-frame viewpoints are converted into the TSID-controlled EE frame correctly.
  ament_add_pytest_test(test_head_motion_geometry
    test/test_head_motion_geometry.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )

  # Verify table-belief filtering and safe robot-side viewpoint generation.
  ament_add_pytest_test(test_table_explorer
    test/test_table_explorer.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

ament_package()
