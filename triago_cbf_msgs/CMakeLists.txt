cmake_minimum_required(VERSION 3.8)
project(triago_cbf_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED) #Needed?

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/CBFParams.msg"
  "msg/CBFVision.msg"
  "msg/GraspStateUpdate.msg"
  "msg/HandoverSkillActivation.msg"
  "msg/ObjectRelativeProDMPInit.msg"
  "msg/HandoverSkillReady.msg"
  DEPENDENCIES std_msgs geometry_msgs
)
ament_package()
