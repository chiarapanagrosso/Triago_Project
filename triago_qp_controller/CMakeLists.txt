cmake_minimum_required(VERSION 3.8)
project(triago_qp_controller)

# Use an optimized build by default when the user does not specify one.
# An explicit -DCMAKE_BUILD_TYPE=Debug/RelWithDebInfo/... still overrides this.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(
    CMAKE_BUILD_TYPE
    Release
    CACHE STRING "Build type"
    FORCE
  )

  set_property(
    CACHE CMAKE_BUILD_TYPE
    PROPERTY STRINGS
      Debug
      Release
      RelWithDebInfo
      MinSizeRel
  )
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()

set(CMAKE_CXX_STANDARD_REQUIRED ON)

message(
  STATUS
  "${PROJECT_NAME}: CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
  )
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(triago_cbf_msgs REQUIRED)
find_package(triago_qp_msgs REQUIRED)
find_package(casadi REQUIRED)
find_package(urdf)

option(
  BUILD_QP_DIAGNOSTIC_TOOLS
  "Build the opt-in full-rate QP diagnostic executable"
  OFF
)

add_library(qp_controller src/qp_controller.cpp)

target_include_directories(qp_controller PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${EIGEN3_INCLUDE_DIR}
  $<INSTALL_INTERFACE:include>)

ament_target_dependencies(qp_controller
  rclcpp
  triago_cbf_msgs
  triago_qp_msgs
  sensor_msgs
  std_msgs
  geometry_msgs
  urdf
)

target_link_libraries(qp_controller
  rclcpp::rclcpp
  Eigen3::Eigen
  pinocchio::pinocchio
  casadi
)

add_executable(qp_controller_node src/qp_controller_node.cpp)
target_link_libraries(qp_controller_node qp_controller)

if(BUILD_QP_DIAGNOSTIC_TOOLS)
  add_library(qp_controller_diagnostic test/diagnostic/src/qp_controller_diagnostic.cpp)
  target_include_directories(qp_controller_diagnostic PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIR}
    $<INSTALL_INTERFACE:include>)
  ament_target_dependencies(qp_controller_diagnostic
    rclcpp
    triago_cbf_msgs
    triago_qp_msgs
    sensor_msgs
    std_msgs
    geometry_msgs
    urdf
  )
  target_link_libraries(qp_controller_diagnostic
    rclcpp::rclcpp
    Eigen3::Eigen
    pinocchio::pinocchio
    casadi
  )
  add_executable(qp_controller_diagnostic_node src/qp_controller_node.cpp)
  target_link_libraries(qp_controller_diagnostic_node qp_controller_diagnostic)
  install(TARGETS qp_controller_diagnostic_node
    DESTINATION lib/${PROJECT_NAME}
  )
  install(PROGRAMS
    test/diagnostic/scripts/qp_cbf_diagnostic_plotter.py
    test/diagnostic/scripts/qp_command_replay.py
    DESTINATION lib/${PROJECT_NAME}
  )
  # simulation_diagnostic.launch.py, simulation_qp_cbf_direct_velocity.launch.py,
  # and simulation_qp_cbf_raw_state_timer_100hz.launch.py are kept under
  # test/diagnostic/launch/ as historical records only: they call
  # simulation.launch.py's generate_launch_description() with executable-
  # selection keyword arguments that no longer exist now that production has
  # a single velocity source, so they are not installed or runnable as-is.
  # qp_command_replay.launch.py has no such dependency and remains usable.
  install(FILES
    test/diagnostic/launch/qp_command_replay.launch.py
    DESTINATION share/${PROJECT_NAME}/test/diagnostic/launch
  )
endif()

add_executable(send_target src/send_target.cpp)
ament_target_dependencies(send_target
  rclcpp
  std_msgs
  visualization_msgs
  triago_qp_msgs
)
target_link_libraries(send_target qp_controller)

install(TARGETS
  qp_controller_node
  send_target
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/visualizer_node.py
  scripts/base_stabilizer_node.py
  scripts/base_drift_evaluator.py
  scripts/latency_echo.py
  scripts/qp_cost_share_plotter.py
  scripts/randomize_handover_objects.py
  scripts/robot_model_filter.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch rviz worlds models config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_QP_DIAGNOSTIC_TOOLS)
  install(FILES
    test/diagnostic/docs/DIAGNOSTICS.md
    test/diagnostic/docs/QP_CBF_MATHEMATICAL_FORMULATION.md
    DESTINATION share/${PROJECT_NAME}/test/diagnostic/docs
  )
endif()

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_qp_head_exploration
    test/test_qp_head_exploration.py
  )
  ament_add_pytest_test(test_multi_view_rviz
    test/test_multi_view_rviz.py
  )
  if(BUILD_QP_DIAGNOSTIC_TOOLS)
    ament_add_pytest_test(test_qp_diagnostic
      test/diagnostic/test/test_qp_diagnostic.py
    )
    ament_add_pytest_test(test_qp_command_replay
      test/diagnostic/test/test_qp_command_replay.py
    )
    ament_add_pytest_test(test_qp_cbf_diagnostic_toolchain
      test/diagnostic/test/test_qp_cbf_diagnostic_toolchain.py
    )
    ament_add_pytest_test(test_qp_raw_state_timer
      test/diagnostic/test/test_qp_raw_state_timer.py
    )
  endif()
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
