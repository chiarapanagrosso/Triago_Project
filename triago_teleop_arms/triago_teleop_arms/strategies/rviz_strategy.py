from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, Marker
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from visualization_msgs.msg import InteractiveMarkerFeedback
from .base_strategy import InputStrategy

class RVizStrategy(InputStrategy):
    def init_strategy(self, manager):
        self.manager = manager
        manager.declare_parameter('rviz.marker_scale', 0.2)
        manager.declare_parameter('rviz.sphere_scale', 0.06)
        manager.declare_parameter('rviz.initialization_poll_s', 0.1)
        self.marker_scale = float(manager.param('rviz.marker_scale'))
        self.sphere_scale = float(manager.param('rviz.sphere_scale'))
        
        # Instantiate the Server using the TargetManager node as host
        self.server = InteractiveMarkerServer(self.manager, 'target_markers')
        
        self.markers_spawned = False

        # We assume the grippers start in the 'open' position.
        self.gripper_states = {
            'left': 'open',
            'right': 'open'
        }
        
        # Create a temporary timer to wait for the manager to get the real initial poses.
        # It checks every 0.1 seconds.
        self.init_timer = self.manager.create_timer(float(manager.param('rviz.initialization_poll_s')), self.wait_for_initial_pose)

    def wait_for_initial_pose(self):
        """Waits for the TargetManager to receive the real EE poses before spawning markers."""
        if self.manager.is_initialized and not self.markers_spawned:
            
            # Read the real starting coordinates from the initialized manager
            pos_right = self.manager.p_curr_right.tolist()
            pos_left = self.manager.p_curr_left.tolist()
            
            # Create the two markers for the arms exactly at their current poses
            self.create_marker('right_arm', pos_right, [0.0, 1.0, 1.0]) # Cyan for Right
            self.create_marker('left_arm',  pos_left, [1.0, 1.0, 0.0])  # Yellow for Left
            
            # Apply changes to make them appear in RViz
            self.server.applyChanges()
            self.manager.get_logger().info(
                f"RViz Markers spawned at current poses!\n"
                f"  -> Right: {pos_right[0]:.2f}, {pos_right[1]:.2f}, {pos_right[2]:.2f}\n"
                f"  -> Left:  {pos_left[0]:.2f}, {pos_left[1]:.2f}, {pos_left[2]:.2f}"
            )
            
            # Flag as done and cancel the timer so it never runs again
            self.markers_spawned = True
            self.init_timer.cancel()

    def create_marker(self, name, position, color):
        """Builds the 3D graphics and physical controls (X, Y, Z axes) for the marker."""
        int_marker = InteractiveMarker()
        
        # Use base_footprint as the absolute reference frame
        int_marker.header.frame_id = self.manager.base_frame
        int_marker.name = name
        int_marker.description = f"Target {name}"
        int_marker.scale = self.marker_scale

        # Set the marker exactly at the received position
        int_marker.pose.position.x = float(position[0])
        int_marker.pose.position.y = float(position[1])
        int_marker.pose.position.z = float(position[2])

        # --- A. VISUAL PART (The Central Sphere) ---
        sphere_marker = Marker()
        sphere_marker.type = Marker.SPHERE
        sphere_marker.scale.x = self.sphere_scale
        sphere_marker.scale.y = self.sphere_scale
        sphere_marker.scale.z = self.sphere_scale
        sphere_marker.color.r = color[0]
        sphere_marker.color.g = color[1]
        sphere_marker.color.b = color[2]
        sphere_marker.color.a = 0.8

        sphere_control = InteractiveMarkerControl()
        sphere_control.always_visible = True
        sphere_control.name = "gripper_toggle_button"
        sphere_control.markers.append(sphere_marker)
        # Setting interaction mode to BUTTON generates BUTTON_CLICK events
        sphere_control.interaction_mode = InteractiveMarkerControl.BUTTON
        int_marker.controls.append(sphere_control)

        # --- B. INTERACTIVE PART (Dragging Axes) ---
        # X Axis (Red)
        control_x = InteractiveMarkerControl()
        control_x.name = "move_x"
        control_x.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
        control_x.orientation.w = 1.0; control_x.orientation.x = 1.0; control_x.orientation.y = 0.0; control_x.orientation.z = 0.0
        int_marker.controls.append(control_x)

        # Y Axis (Green)
        control_y = InteractiveMarkerControl()
        control_y.name = "move_y"
        control_y.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
        control_y.orientation.w = 1.0; control_y.orientation.x = 0.0; control_y.orientation.y = 1.0; control_y.orientation.z = 0.0
        int_marker.controls.append(control_y)

        # Z Axis (Blue)
        control_z = InteractiveMarkerControl()
        control_z.name = "move_z"
        control_z.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
        control_z.orientation.w = 1.0; control_z.orientation.x = 0.0; control_z.orientation.y = 0.0; control_z.orientation.z = 1.0
        int_marker.controls.append(control_z)

        # Insert the marker into the server and bind the callback
        self.server.insert(int_marker, feedback_callback=self.process_feedback)

    def process_feedback(self, feedback: InteractiveMarkerFeedback):
        """This function triggers automatically every time the marker is interacted with in RViz."""
        """Triggers for spatial movements and button clicks."""

        # Determine which arm was moved based on the marker name
        arm = 'right' if 'right' in feedback.marker_name else 'left'
        # We only want to send the command when the user releases the mouse button
        if feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP:
            
            # Send the target pose to the TargetManager
            self.manager.set_goal_pose(
                arm, 
                feedback.pose.position.x, 
                feedback.pose.position.y, 
                feedback.pose.position.z
            )
        elif feedback.event_type == InteractiveMarkerFeedback.BUTTON_CLICK:

            # Query the ACTUAL gripper state instead of a locally-cached toggle,
            # so a failed grasp attempt (fingers never closed) doesn't leave the
            # next click sending 'open' for a gripper that's still open.
            is_closed = self.manager.is_gripper_closed(arm)
            new_state = 'open' if is_closed else 'close'
            self.gripper_states[arm] = new_state

            # Execute the movement
            self.manager.request_gripper(arm, new_state, source='rviz')
