cmake_minimum_required(VERSION 3.8)
project(triago_qp_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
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

# Generate the QP source with temporary optical-frame position/orientation CLFs.
# Their activation is a runtime parameter, so enabling or disabling exploration
# does not rebuild the solver. Whenever the head CLFs are active, the normal
# vision-CBF rows are made vacuous while collision CBFs, arm CLFs, joint limits
# and the hard CBF safety gate remain active.
set(QP_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(QP_GENERATED_SOURCE ${QP_GENERATED_DIR}/qp_controller.cpp)
add_custom_command(
  OUTPUT ${QP_GENERATED_SOURCE}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${QP_GENERATED_DIR}
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/qp_head_ownership_patch.py
    --input ${CMAKE_CURRENT_SOURCE_DIR}/src/qp_controller.cpp
    --output ${QP_GENERATED_SOURCE}
  # ROS 2 Humble's CasADi exposes positional vertcat overloads for at most six
  # arguments. Convert the eight-block head-CLF decision vector to the supported
  # std::vector<MX> overload before compiling the generated source.
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/qp_casadi_compat_patch.py
    --path ${QP_GENERATED_SOURCE}
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qp_controller.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/qp_head_ownership_patch.py
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/qp_casadi_compat_patch.py
  COMMENT "Generating QP controller with camera-viewpoint CLFs"
  VERBATIM
)

add_library(qp_controller ${QP_GENERATED_SOURCE})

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
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch rviz worlds models config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_qp_head_ownership_patch
    test/test_qp_head_ownership_patch.py
  )
  ament_add_pytest_test(test_qp_casadi_compat_patch
    test/test_qp_casadi_compat_patch.py
  )

  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
