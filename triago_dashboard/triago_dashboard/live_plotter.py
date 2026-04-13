from std_msgs.msg import Float64MultiArray, Float64
from sensor_msgs.msg import JointState
from triago_cbf_msgs.msg import CBFParams
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
import threading
from collections import deque
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# --- INRIA Research Standard: Bimanual State Monitor ---

class TriagoDashboard(Node):
    # Constructor: Sets up 4-quadrant monitoring for 14 DoF total
    def __init__(self):
        super().__init__('triago_dashboard',parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        
        # 1. Configuration: Define the exact joint names for both arms
        self.history_len = 500  # Buffer size
        self.left_joints = [f'arm_left_{i}_joint' for i in range(1, 8)]
        self.right_joints = [f'arm_right_{i}_joint' for i in range(1, 8)]
        # Combine for easy lookup
        self.all_joints = self.left_joints + self.right_joints
        
        # 2. Data Buffers: We need Position (q) and Velocity (dq)
        self.time_buffer = deque(maxlen=self.history_len)
        self.q_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}
        self.dq_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}

        # 3. Slack Buffers
        self.slack_buffer = deque(maxlen=self.history_len)
        self.slack_time = deque(maxlen=self.history_len)
        
        # 4. Error Buffers (Time-synced to the check)
        self.err_time = deque(maxlen=self.history_len)
        self.err_pos_r = deque(maxlen=self.history_len)
        self.err_pos_l = deque(maxlen=self.history_len)
        self.err_vel_r = deque(maxlen=self.history_len)
        self.err_vel_l = deque(maxlen=self.history_len)

        # 5. Buffer per la CBF 
        self.cbf_time = deque(maxlen=self.history_len)
        self.cbf_val = deque(maxlen=self.history_len)

        # 6. Buffer per Traiettoria 3D (X, Y, Z per Braccio Destro e Sinistro)
        self.traj_time = deque(maxlen=self.history_len)
        self.pos_ref_r = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_real_r = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_ref_l = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_real_l = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        
        
        # 7. Buffer per i Comandi di Velocità (u)
        self.u_cmd_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}


        # 8. Buffer FOR Lagrange Multipliers 
        self.lagrange_cbf_time = deque(maxlen=self.history_len)
        self.lagrange_joints_time = deque(maxlen=self.history_len)
        self.lagrange_cbf = deque(maxlen=self.history_len)
        self.lagrange_left = {name: deque(maxlen=self.history_len) for name in self.left_joints}
        self.lagrange_right = {name: deque(maxlen=self.history_len) for name in self.right_joints}


        # 9. Buffer per Frequenza di esecuzione del QP e CBF
        self.freq_qp = deque(maxlen=self.history_len)
        self.freq_cbf = deque(maxlen=self.history_len)
        self.freq_qp_time = deque(maxlen=self.history_len)
        self.freq_cbf_time = deque(maxlen=self.history_len)




        # [ADD] State Storage (To hold latest values between callbacks)
        self.latest_ref = None
        self.latest_real = None
 
        # 3. State Management
        self.first_msg_time = None
        self.warned_no_velocity = False

        # 4. QoS: Best Effort is critical for high-freq plotting without lag
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # 1. Slack  and Lagrangian Subscribers
        self.create_subscription(Float64, '/qp_debug/slack', self.slack_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_cbf_multipliers', self.lagrange_cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        # 2. Reference from Trajectory Generator Subscriber
        self.create_subscription(Float64MultiArray, '/trajectory/reference_state', self.cb_ref, qos_profile)

        # 3.. Real State from QP Controller Subscriber
        self.create_subscription(Float64MultiArray, '/qp_debug/ee_real', self.cb_real, qos_profile)

        # 4. CBF value
        self.create_subscription(Float64, '/triago/cbf_val', self.cbf_callback, qos_profile)

        #5. QP Commands
        self.create_subscription(Float64MultiArray, '/arm_left_joint_space_controller_vel/joint_velocity_cmd', self.cmd_left_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_right_joint_space_controller_vel/joint_velocity_cmd', self.cmd_right_callback, qos_profile)

        # 6. Joint States (for q and dq)
        self.subscription = self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)

        #7 Performance Metrics (QP and CBF Frequencies)
        self.create_subscription(Float64, '/qp_debug/freq_qp', self.freq_qp_callback, qos_profile)
        self.create_subscription(Float64, '/triago/freq_cbf', self.freq_cbf_callback, qos_profile)
                

        self.get_logger().info('Dashboard Initialized. Waiting for 14-DoF stream...')
    
    def get_time(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.first_msg_time is None:
            self.first_msg_time = now  # worst case: set twice, negligible error
        return now - self.first_msg_time
    
    def cb_ref(self, msg):
        # Just store the latest reference data [12 floats]
        self.latest_ref = np.array(msg.data)

    def cb_real(self, msg):
        # This is where we calculate the error
        if self.latest_ref is None:
            return # Cannot compute error yet
            
        real = np.array(msg.data)
        ref = self.latest_ref
        t = self.get_time()
        
        # Data Structure: 0:3=PosR, 3:6=VelR, 6:9=PosL, 9:12=VelL
        self.traj_time.append(t)
        self.pos_ref_r['x'].append(ref[0]); self.pos_ref_r['y'].append(ref[1]); self.pos_ref_r['z'].append(ref[2])
        self.pos_real_r['x'].append(real[0]); self.pos_real_r['y'].append(real[1]); self.pos_real_r['z'].append(real[2])

        self.pos_ref_l['x'].append(ref[6]); self.pos_ref_l['y'].append(ref[7]); self.pos_ref_l['z'].append(ref[8])
        self.pos_real_l['x'].append(real[6]); self.pos_real_l['y'].append(real[7]); self.pos_real_l['z'].append(real[8])

        
        # Compute Norms (Euclidean Distance)
        # Right Arm
        e_p_r = np.linalg.norm(ref[0:3] - real[0:3])
        e_v_r = np.linalg.norm(ref[3:6] - real[3:6])
        
        # Left Arm
        e_p_l = np.linalg.norm(ref[6:9] - real[6:9])
        e_v_l = np.linalg.norm(ref[9:12] - real[9:12])
        
        # Store
        self.err_time.append(t)
        self.err_pos_r.append(e_p_r)
        self.err_vel_r.append(e_v_r)
        self.err_pos_l.append(e_p_l)
        self.err_vel_l.append(e_v_l)

    def slack_callback(self, msg):
        t = self.get_time()  
        self.slack_time.append(t)
        self.slack_buffer.append(msg.data)
    
    def lagrange_joints_callback(self, msg):
        self.lagrange_joints_time.append(self.get_time())
        if len(msg.data) >= 21: #7 Head + 7 Left + 7 Right
            for i, j in enumerate(self.left_joints):
                self.lagrange_left[j].append(msg.data[7 + i])
            for i, j in enumerate(self.right_joints):
                self.lagrange_right[j].append(msg.data[14 + i])
    
    def lagrange_cbf_callback(self, msg):
        self.lagrange_cbf_time.append(self.get_time())
        self.lagrange_cbf.append(msg.data[0])

    
    def listener_callback(self, msg):
        # REMOVE the manual stamp parsing — use the same clock as slack_callback
        t = self.get_time()

        if len(msg.name) != len(msg.position): return
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        if not all(j in name_to_idx for j in self.all_joints):
            return

        self.time_buffer.append(t)

        has_velocity = len(msg.velocity) == len(msg.position)
        if not has_velocity and not self.warned_no_velocity:
            self.get_logger().warning("Driver is NOT publishing velocities! Plotting zeros.")
            self.warned_no_velocity = True

        for j in self.all_joints:
            idx = name_to_idx[j]
            self.q_buffers[j].append(msg.position[idx])
            self.dq_buffers[j].append(msg.velocity[idx] if has_velocity else 0.0)
    
    def cbf_callback(self, msg):
        t = self.get_time()
        self.cbf_time.append(t)
        self.cbf_val.append(msg.data)

    def cmd_left_callback(self, msg):
        t = self.get_time()
        for i, j in enumerate(self.left_joints):
            self.u_cmd_buffers[j].append(msg.data[i])
    
    def cmd_right_callback(self, msg):
        t = self.get_time()
        for i, j in enumerate(self.right_joints):
            self.u_cmd_buffers[j].append(msg.data[i])

    def freq_qp_callback(self, msg):
        self.freq_qp_time.append(self.get_time())
        self.freq_qp.append(msg.data)

    def freq_cbf_callback(self, msg):
        self.freq_cbf_time.append(self.get_time())
        self.freq_cbf.append(msg.data)
    


# Threading wrapper for ROS spin
def ros_thread_entry(node):
    try:
        rclpy.spin(node)
    except Exception:
        pass

def update_plot(frame, node, lines_map, ax_joints, ax_safe, ax_error, ax_freq, fig2, fig3, fig4, fig5):
    artists = []
    
    # --- PART 1: JOINTS --- (unchanged)
    if node.time_buffer:
        t = list(node.time_buffer)
        window = 10.0        

        for j in node.all_joints:
            # Posizione
            m_pos = min(len(t), len(node.q_buffers[j]))
            lines_map[j + '_pos'].set_data(t[:m_pos], list(node.q_buffers[j])[:m_pos])
            artists.append(lines_map[j + '_pos'])
            
            # Velocità e u_cmd
            m_vel = min(len(t), len(node.dq_buffers[j]))
            lines_map[j + '_vel'].set_data(t[:m_vel], list(node.dq_buffers[j])[:m_vel])
            artists.append(lines_map[j + '_vel'])

            m_cmd = min(len(t), len(node.u_cmd_buffers[j]))
            if m_cmd > 0:
                lines_map[j + '_cmd'].set_data(t[:m_cmd], list(node.u_cmd_buffers[j])[:m_cmd])
                artists.append(lines_map[j + '_cmd'])


        for ax in ax_joints.flatten():
            if len(t) > 0:
                ax.set_xlim(max(t) - window, max(t) + 0.1)
                ax.relim()
                ax.autoscale_view(scalex=False, scaley=True)

    # --- PART 2: SLACK and CBF and Lagrange---
    if node.slack_time:
        t_s = list(node.slack_time)
        data_s = list(node.slack_buffer)
        min_len = min(len(t_s), len(data_s))
        
        if min_len > 0:
            t_s = t_s[:min_len]
            y_s = data_s[:min_len]
            
            lines_map['slack'].set_data(t_s, y_s)
            artists.append(lines_map['slack'])

            max_val = np.max(np.abs(y_s))
            window = 10.0  # seconds

            ax_safe[0].set_xlim(max(t_s) - window, max(t_s) + 0.1)

            if max_val < 1e-6:
                ax_safe[0].set_ylim(-0.1, 1.0)
            else:
                ax_safe[0].relim()
                ax_safe[0].autoscale_view(scalex=False, scaley=True)

    if node.cbf_time:
        t_c = list(node.cbf_time)
        data_c = list(node.cbf_val)
        min_len_c = min(len(t_c), len(data_c))
        
        if min_len_c > 0:
            t_c = t_c[:min_len_c]
            y_c = data_c[:min_len_c]
            
            lines_map['cbf'].set_data(t_c, y_c)
            artists.append(lines_map['cbf'])
            window = 10.0 

            ax_safe[1].set_xlim(max(t_c) - window, max(t_c) + 0.1)
            ax_safe[1].relim()
            ax_safe[1].autoscale_view(scalex=False, scaley=True)

    if node.lagrange_cbf_time:
        t = list(node.lagrange_cbf_time); d = list(node.lagrange_cbf); m = min(len(t), len(d))
        lines_map['lag_cbf'].set_data(t[:m], d[:m])
        artists.append(lines_map['lag_cbf'])
        ax_safe[2].set_xlim(t[-1] - window, t[-1] + 0.1)
        ax_safe[2].relim(); ax_safe[2].autoscale_view(scalex=False, scaley=True)

    if node.lagrange_joints_time:
        t = list(node.lagrange_joints_time)
        for arm_joints, arm_buf, ax_idx in [(node.left_joints, node.lagrange_left, 3), (node.right_joints, node.lagrange_right, 4)]:
            for j in arm_joints:
                data = list(arm_buf[j])
                m = min(len(t), len(data))
                if m > 0:
                    lines_map[j + '_lag'].set_data(t[:m], data[:m])
                    artists.append(lines_map[j + '_lag'])
            ax_safe[ax_idx].set_xlim(t[-1] - window, t[-1] + 0.1)
            ax_safe[ax_idx].relim(); ax_safe[ax_idx].autoscale_view(scalex=False, scaley=True)

    # if node.lagrange_time:
    #     t_l = list(node.lagrange_time)
    #     m_cbf = min(len(t_l), len(node.lagrange_cbf))
    #     if m_cbf > 0:
    #         lines_map['lag_cbf'].set_data(t_l[:m_cbf], list(node.lagrange_cbf)[:m_cbf])
    #         artists.append(lines_map['lag_cbf'])

    #     for j in node.left_joints:
    #         y_l = list(node.lagrange_left[j])
    #         m = min(len(t_l), len(y_l))
    #         if m > 0:
    #             lines_map[j + '_lag'].set_data(t_l[:m], y_l[:m])
    #             artists.append(lines_map[j + '_lag'])
                
    #     for j in node.right_joints:
    #         y_r = list(node.lagrange_right[j])
    #         m = min(len(t_l), len(y_r))
    #         if m > 0:
    #             lines_map[j + '_lag'].set_data(t_l[:m], y_r[:m])
    #             artists.append(lines_map[j + '_lag'])

    #     for ax in [ax_safe[2], ax_safe[3],ax_safe[4]]:
    #         if len(t_l) > 0:
    #             ax.set_xlim(max(t_l) - 10.0, max(t_l) + 0.1)
    #             ax.relim()
    #             ax.autoscale_view(scalex=False, scaley=True)
        

    # --- PART 3: ERRORS ---
    if node.err_time:
        t_e = list(node.err_time)
        # Helper to sync length
        def set_line(key, buffer):
            y = list(buffer)
            m = min(len(t_e), len(y))
            if m > 0:
                lines_map[key].set_data(t_e[:m], y[:m])
                artists.append(lines_map[key])  


        set_line('err_pos_r', node.err_pos_r)
        set_line('err_pos_l', node.err_pos_l)
        set_line('err_vel_r', node.err_vel_r)
        set_line('err_vel_l', node.err_vel_l)

        # Scale
        current_max_time = t_e[-1]
        view_min = max(0, current_max_time - 10)
        view_max = current_max_time + 0.1
        
        for ax in ax_error:
            ax.set_xlim(view_min, view_max)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        fig2.canvas.draw_idle()
        fig3.canvas.draw_idle()

    # --- PART 4: FREQUENCIES ---
    if node.freq_qp_time:
        t_f = list(node.freq_qp_time)
        f_qp = list(node.freq_qp)
        m_qp = min(len(t_f), len(node.freq_qp))

        if m_qp > 0:
            lines_map['freq_qp'].set_data(t_f[:m_qp], f_qp[:m_qp])
            artists.append(lines_map['freq_qp'])
            ax_freq[0].set_xlim(max(t_f) - 10.0, max(t_f) + 0.1); 
            ax_freq[0].relim(); 
            ax_freq[0].autoscale_view(scalex=False, scaley=True)

    if node.freq_cbf_time:
        t_cbf = list(node.freq_cbf_time)
        f_cbf = list(node.freq_cbf)
        m_cbf = min(len(t_cbf), len(f_cbf))
        
        if m_cbf > 0:
            lines_map['freq_cbf'].set_data(t_cbf[:m_cbf], f_cbf[:m_cbf])
            artists.append(lines_map['freq_cbf'])
            ax_freq[1].set_xlim(max(t_cbf) - 10.0, max(t_cbf) + 0.1)
            ax_freq[1].relim()
            ax_freq[1].autoscale_view(scalex=False, scaley=True)

    fig4.canvas.draw_idle()

    # --- PART 5: TRAJECTORY 3D ---
    if node.traj_time:
        def update_3d_line(key, buffer_set):
            x = list(buffer_set['x'])
            y = list(buffer_set['y']) 
            z = list(buffer_set['z'])
            lines_map[key].set_data(x, y)
            lines_map[key].set_3d_properties(z)
            artists.append(lines_map[key])
            
        update_3d_line('traj_ref_r', node.pos_ref_r)
        update_3d_line('traj_real_r', node.pos_real_r)
        update_3d_line('traj_ref_l', node.pos_ref_l)
        update_3d_line('traj_real_l', node.pos_real_l)

        fig5.canvas.draw_idle()

    return artists

def main(args=None):
    rclpy.init(args=args)
    node = TriagoDashboard()
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    spinner = threading.Thread(target=ros_thread_entry, args=(node,), daemon=True)
    spinner.start()

    # --- WINDOW 1: JOINTS (2x2) ---
    fig1, axs1 = plt.subplots(2, 2, figsize=(12, 8)) 
    fig1.suptitle('Bimanual State: $q$, $\dot{q}$ and $u_{cmd}$', fontsize=14)

    axs1[0, 0].set_title('Left Joint Position')
    axs1[0, 1].set_title('Right Joint Position')
    axs1[1, 0].set_title('Left Joint Velocity')
    axs1[1, 1].set_title('Right Joint Velocity')

    lines_map = {}
    colors = plt.cm.jet(np.linspace(0, 1, 7))

    def setup_ax(ax, joints, suffix, is_vel):
        ax.grid(True)
        if is_vel:
            ax.set_xlabel('Time [s]') 
        
        for i, j in enumerate(joints):
            l, = ax.plot([], [], color=colors[i])
            lines_map[j + suffix] = l
            
            if is_vel:
                l_cmd, = ax.plot([], [], color=colors[i], linestyle='--', alpha=0.5, linewidth=2)
                lines_map[j + '_cmd'] = l_cmd

    setup_ax(axs1[0,0], node.left_joints, '_pos', False)
    setup_ax(axs1[1,0], node.left_joints, '_vel', True)
    setup_ax(axs1[0,1], node.right_joints, '_pos', False)
    setup_ax(axs1[1,1], node.right_joints, '_vel', True)

    joint_legend_lines = [Line2D([0], [0], color=colors[i], lw=2) for i in range(7)]
    joint_legend_labels = [f'Joint {i+1}' for i in range(7)]
    style_legend_lines = [
        Line2D([0], [0], color='black', linestyle='-', lw=1.5),
        Line2D([0], [0], color='black', linestyle='--', alpha=0.6, lw=2)
    ]
    style_legend_labels = [r'Actual Vel ($\dot{q}$)', r'QP Cmd($u_{cmd}$)']

    fig1.subplots_adjust(right=0.85, hspace=0.3)
    leg1 = fig1.legend(joint_legend_lines, joint_legend_labels, loc='upper left', title='Joints', borderaxespad=0.5)
    fig1.legend(style_legend_lines, style_legend_labels, loc='center left', title='Line Styles', borderaxespad=0.5)
    
    # --- WINDOW 2: SLACK ---
    fig2, axs2 = plt.subplots(5,1, figsize=(8, 10), sharex=True)
    fig2.suptitle('QP Safety, Relaxation & Lagrange Multipliers')
    
    # Slack 
    l_slack, = axs2[0].plot([], [], 'r-', label=r'$\delta$')
    axs2[0].set_ylabel('Slack Value')
    axs2[0].grid(True); axs2[0].legend(loc='upper right')
    lines_map['slack'] = l_slack

    # CBF 
    l_cbf, = axs2[1].plot([], [], 'g-', label=r'CBF Value')
    axs2[1].axhline(y=0, color='r', linestyle='--') 
    axs2[1].set_ylabel('Distance to Barrier')
    axs2[1].grid(True); axs2[1].legend(loc='upper right')
    lines_map['cbf'] = l_cbf   

    # Lagrange CBF Multipliers
    l_lag_cbf, = axs2[2].plot([], [], 'm-', label=r'$\lambda_{CBF}$')
    axs2[2].axhline(y=0, color='r', linestyle=':') 
    axs2[2].set_ylabel(r'$\lambda_{CBF}$') 
    axs2[2].set_title('Lagrangian Constraints', fontsize=9, pad=3)
    axs2[2].grid(True)
    axs2[2].legend(loc='upper right')
    lines_map['l_lag_cbf'] = l_lag_cbf
    lines_map.update({'slack': l_slack, 'cbf': l_cbf, 'lag_cbf': l_lag_cbf})
    
    # Lagrange Joint Multipliers 
    axs2[3].set_ylabel(r'$\lambda_{LEFT}$'); axs2[3].grid(True)
    axs2[3].set_title('Left Arm Box Constraints', fontsize=9, pad=3)
    axs2[4].set_ylabel(r'$\lambda_{RIGHT}$'); axs2[4].grid(True)
    axs2[4].set_title('Right Arm Box Constraints', fontsize=9, pad=3)
    axs2[4].set_xlabel('Time [s]')

    for i, j in enumerate(node.left_joints):
        l, = axs2[3].plot([], [], color=colors[i])
        lines_map[j + '_lag'] = l
        
    for i, j in enumerate(node.right_joints):
        l, = axs2[4].plot([], [], color=colors[i])
        lines_map[j + '_lag'] = l


    axs2[3].legend(joint_legend_lines, joint_legend_labels, loc='center left', bbox_to_anchor=(1, -0.2), fontsize='x-small')


    # Window 3: Cartesian Error
    fig3, axs3 = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    fig3.suptitle('Task Space Cartesian Error Norm')
    
    # Position Error
    l_epr, = axs3[0].plot([], [], 'r-', label=r'$e_{Right}$')
    l_epl, = axs3[0].plot([], [], 'b-', label=r'$e_{Left}$')
    axs3[0].set_ylabel('Error [m]')
    axs3[0].grid(True); axs3[0].legend()
    lines_map['err_pos_r'] = l_epr
    lines_map['err_pos_l'] = l_epl
    
    # Velocity Error
    l_evr, = axs3[1].plot([], [], 'r--', label=r'$\dot{e}_{Right}$')
    l_evl, = axs3[1].plot([], [], 'b--', label=r'$\dot{e}_{Left}$')
    axs3[1].set_ylabel('Error [m/s]')
    axs3[1].set_xlabel('Time [s]')
    axs3[1].grid(True); axs3[1].legend()
    lines_map['err_vel_r'] = l_evr
    lines_map['err_vel_l'] = l_evl

    # Window 4: Computation Metrics
    fig4, ax4 = plt.subplots(2, 1, figsize=(6, 6))
    fig4.suptitle('Real-Time Performance')
    l_freq_qp, = ax4[0].plot([], [], 'b-', label='QP Controller (Hz)')
    l_freq_cbf, = ax4[1].plot([], [], 'g-', label='CBF Constructor (Hz)')
    ax4[1].axhline(y=100, color='r', linestyle=':', label='Target RT (1Hz)') 
    ax4[0].set_ylabel('Frequency [Hz]'); ax4[0].grid(True); ax4[0].legend()
    ax4[1].set_ylabel('Frequency [Hz]'); ax4[1].set_xlabel('Time [s]'); ax4[1].grid(True); ax4[1].legend()
    lines_map.update({'freq_qp': l_freq_qp, 'freq_cbf': l_freq_cbf})


    # Window 5: Trajectory 3D
    fig5 = plt.figure(figsize=(8, 8))
    ax5 = fig5.add_subplot(111, projection='3d')
    fig5.suptitle('Bimanual 3D Task Space Trajectories')
    
    l_ref_r, = ax5.plot([], [], [], 'r--', label='Ref Right', alpha=0.6)
    l_real_r, = ax5.plot([], [], [], 'r-', label='Real Right', linewidth=2)
    l_ref_l, = ax5.plot([], [], [], 'b--', label='Ref Left', alpha=0.6)
    l_real_l, = ax5.plot([], [], [], 'b-', label='Real Left', linewidth=2)
    
    lines_map.update({'traj_ref_r': l_ref_r, 'traj_real_r': l_real_r, 'traj_ref_l': l_ref_l, 'traj_real_l': l_real_l})
    
    # l_traj_ref, = ax4.plot([], [], [], 'r--', label='Reference rigth', alpha=0.5)
    # l_traj_real, = ax4.plot([], [], [], 'b-', label='Real EE', linewidth=2) 
    # lines_map['traj_ref'] = l_traj_ref
    # lines_map['traj_real'] = l_traj_real

    ax5.legend()
    ax5.set_xlim(-1.0, 1.0)
    ax5.set_ylim(-1.0, 1.0)
    ax5.set_zlim(0.0, 1.0)
    ax5.set_xlabel('X [m]'); ax5.set_ylabel('Y [m]'); ax5.set_zlabel('Z [m]')
    ax5.legend()

    # --- ANIMATION ---
    # We drive the animation from fig1, but update both
    ani = FuncAnimation(fig1, update_plot, fargs=(node, lines_map, axs1, axs2, axs3, ax4, fig2, fig3, fig4, fig5), interval=100)
    
    plt.show()
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()