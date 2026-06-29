cmake_minimum_required(VERSION 3.8)
project(shared_autonomy_arbitrator)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(triago_qp_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

# --- Core arbitration library (pure computation, ROS-independent) ---
add_library(${PROJECT_NAME} src/shared_autonomy_arbitrator.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)
ament_export_targets(${PROJECT_NAME}_export HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3)

# --- Arbitration ROS 2 node ---
add_executable(arbitrator_node src/arbitrator_node.cpp)
target_link_libraries(arbitrator_node ${PROJECT_NAME})
target_include_directories(arbitrator_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)
ament_target_dependencies(arbitrator_node
  rclcpp
  geometry_msgs
  std_msgs
  triago_qp_msgs
)

# --- Install rules ---
install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}_export
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS arbitrator_node
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
  ament_lint_auto_find_test_dependencies()

  ament_add_gtest(test_shared_autonomy_arbitrator test/test_shared_autonomy_arbitrator.cpp)
  target_link_libraries(test_shared_autonomy_arbitrator ${PROJECT_NAME})
  target_include_directories(test_shared_autonomy_arbitrator PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
  )
endif()

ament_package()
