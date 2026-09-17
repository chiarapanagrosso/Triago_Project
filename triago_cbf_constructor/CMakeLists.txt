cmake_minimum_required(VERSION 3.8)
project(triago_cbf_constructor)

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

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()


find_package(ament_cmake REQUIRED)

# --- ROS Dependencies ---
find_package(triago_cbf_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(visualization_msgs)
find_package(OpenMP REQUIRED)

# --- System Dependencies ---
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(fcl REQUIRED)

option(
  BUILD_CBF_DIAGNOSTIC_TOOLS
  "Build the opt-in solveHyperplane CBF diagnostic executable"
  OFF
)

# Use pkg-config to find tinyxml2
find_package(PkgConfig REQUIRED)
pkg_check_modules(TINYXML2 REQUIRED tinyxml2)

add_library(triago_cbf_constructor
  src/cbf_optimizer.cpp
)

target_include_directories(triago_cbf_constructor PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${EIGEN3_INCLUDE_DIR}
  ${TINYXML2_INCLUDE_DIRS}
)

# 1. Use ament for ROS packages
ament_target_dependencies(triago_cbf_constructor
  rclcpp
  triago_cbf_msgs
  sensor_msgs
  std_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  visualization_msgs
)

# 2. Use target_link_libraries for System/Non-ROS packages
target_link_libraries(triago_cbf_constructor
  pinocchio::pinocchio
  fcl
  ${TINYXML2_LIBRARIES}
  OpenMP::OpenMP_CXX
)

add_executable(test1_cbf 
  src/test1_cbf.cpp
)

ament_target_dependencies(test1_cbf
  rclcpp
)

# Link against our library
target_link_libraries(test1_cbf
  triago_cbf_constructor
)

if(BUILD_CBF_DIAGNOSTIC_TOOLS)
  add_executable(test1_cbf_diagnostic
    test/diagnostic/src/test1_cbf_diagnostic.cpp
  )
  ament_target_dependencies(test1_cbf_diagnostic
    rclcpp
  )
  target_link_libraries(test1_cbf_diagnostic
    triago_cbf_constructor
  )
  install(TARGETS test1_cbf_diagnostic
    DESTINATION lib/${PROJECT_NAME}
  )
endif()





install(TARGETS triago_cbf_constructor
  EXPORT export_triago_cbf_constructor
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS test1_cbf
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

# ament_export_include_directories(include)
# ament_export_libraries(triago_cbf_constructor)
# ament_export_dependencies(
#   rclcpp
#   sensor_msgs
#   std_msgs
#   geometry_msgs
#   tf2
#   tf2_ros
#   triago_cbf_msgs
#   pinocchio # Exporting pinocchio ensures downstream packages find it too
# )


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
