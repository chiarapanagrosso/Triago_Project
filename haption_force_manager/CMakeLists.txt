cmake_minimum_required(VERSION 3.8)
project(haption_force_manager)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(triago_qp_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

# Add the main executable
add_executable(haption_manager_node src/feedback_node.cpp)
add_executable(haption_force_router src/force_router_node.cpp)

# Specify Include Directories (This allows #include "haption_force_manager/...")
target_include_directories(haption_manager_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)

# Link dependencies to the executable
ament_target_dependencies(haption_manager_node
  rclcpp
  geometry_msgs
  std_msgs
  visualization_msgs
  triago_qp_msgs
)
ament_target_dependencies(haption_force_router rclcpp geometry_msgs std_msgs)
target_include_directories(haption_force_router PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)

# Install rules for the executable
install(TARGETS haption_manager_node haption_force_router
  DESTINATION lib/${PROJECT_NAME}
)

# Install rules for the include directory (useful if other packages need to inherit from your base class)
install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/haption_force_diagnostics.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  # Production-header component tests (Eigen-only, no ROS dependency,
  # matching the dependency contract of model/*.hpp and components/*.hpp).
  ament_add_gtest(test_first_order_filter
    test/test_first_order_filter.cpp)
  target_include_directories(test_first_order_filter PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})

  ament_add_gtest(test_sync_feedback_component
    test/test_sync_feedback_component.cpp)
  target_include_directories(test_sync_feedback_component PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})

  ament_add_gtest(test_guidance_impedance_feedback
    test/test_guidance_impedance_feedback.cpp)
  target_include_directories(test_guidance_impedance_feedback PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})

  ament_add_gtest(test_guidance_renderer_invariants
    test/test_guidance_renderer_invariants.cpp)
  target_include_directories(test_guidance_renderer_invariants PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})

  ament_add_gtest(test_guidance_vec_field_feedback
    test/test_guidance_vec_field_feedback.cpp)
  target_include_directories(test_guidance_vec_field_feedback PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})

  ament_add_gtest(test_haptic_cue_component
    test/test_haptic_cue_component.cpp)
  target_include_directories(test_haptic_cue_component PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${EIGEN3_INCLUDE_DIRS})
endif()

ament_package()
