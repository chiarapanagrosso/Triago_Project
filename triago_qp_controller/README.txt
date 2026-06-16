Launch QP controller in simulation with camera servoing:
ros2 launch triago_qp_controller simulation.launch.py use_vision:=true 

Launch QP controller on real with camera servoing:
ros2 launch triago_qp_controller robot.launch.py use_vision:=true 

To send position and or orientation targets:
ros2 run triago_qp_controller send_target --ros-args -p right_pos:=[0.5,-0.5,1.0] -p right_rpy:=[3.14,0.0,0.0] -p left_pos:=[0.5,0.5,1.0] -p left_rpy:=[3.14,0.0,0.0] -p duration:=5.0 -p v_max:=0.15 -p w_max:=0.3
