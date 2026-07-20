Launch QP controller in simulation with camera servoing:
ros2 launch triago_qp_controller simulation.launch.py use_vision:=true 

Launch QP controller on real with camera servoing:
ros2 launch triago_qp_controller robot.launch.py use_vision:=true 

Both launches start three RViz windows by default: rear teleoperation,
table-side, and object-front. Their default 1920x1080 layout places the main
view on the left half, with the table-side and object-front views stacked on
the right half. To launch only the rear view, append:
multi_view_rviz:=false

To send position and or orientation:
ros2 launch triago_qp_controller send_target.launch.py right_pos:="[0.6, -0.5, 1.0]" right_rpy:="[3.14,0.0,0.0]" left_pos:="[0.6, 0.5, 1.0]" left_rpy:="[3.14,0.0,0.0]" duration:=5.0 v_max:=0.15 w_max:=0.3 

To send position and or orientation AND record:
ros2 launch triago_qp_controller send_target.launch.py right_pos:="[0.6, -0.5, 1.0]" right_rpy:="[3.14,0.0,0.0]" left_pos:="[0.6, 0.5, 1.0]" left_rpy:="[3.14,0.0,0.0]" duration:=5.0 v_max:=0.15 w_max:=0.3 record_bag:=true bag_output:=/path/to/my_bag 

To produce plot from recorded data:
ros2 launch triago_dashboard replay_bag_static_plotter.launch.py bag_path:=/path/to/my_bag is_simulation:=[true/false]
