#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
import os
import yaml 

# Import your custom module
from prodmp_processing.prodmp_extractor import (
    ProDMPExtractor, generate_human_like_dataset, load_demonstrations_from_csv,
    trim_leading_dwell, ensure_quaternion_continuity, quaternions_to_relative_rotvec,
    _quat_conjugate, _quat_multiply, _quat_to_rotvec)
from ament_index_python.packages import get_package_share_directory


class OfflineExtractorNode(Node):
    def __init__(self):
        super().__init__('prodmp_offline_extractor')

        package_share_dir = get_package_share_directory('prodmp_processing')
        default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
        
        default_params = {}
        if os.path.exists(default_yaml_path):
            with open(default_yaml_path, 'r') as file:
                yaml_content = yaml.safe_load(file)
                try:
                    default_params = yaml_content['prodmp_offline_extractor']['ros__parameters']
                    self.get_logger().info(f"Loaded defaults from {default_yaml_path}")
                except KeyError:
                    self.get_logger().warn("YAML found, but missing 'prodmp_offline_extractor/ros__parameters'. Using hardcoded defaults.")
        else:
            self.get_logger().warn(f"Config file not found at {default_yaml_path}. Using hardcoded defaults.")

        self.declare_parameter('data_dir', default_params.get('data_dir', '/tmp/prodmp_data'))
        # NOTE: this key MUST be 'output_filename' to match prodmp_reference_generator.py
        # and the shared_prodmp_params YAML anchor. It was previously declared as
        # 'filename_val', which does not exist as a key in prodmp_params.yaml, so a
        # YAML edit to output_filename silently had no effect on extraction.
        self.declare_parameter('output_filename', default_params.get('output_filename', 'prodmp_extracted_data'))
        self.declare_parameter('alpha_z', default_params.get('alpha_z', 30.0))
        self.declare_parameter('alpha_s', default_params.get('alpha_s', 1.5))
        self.declare_parameter('dt', default_params.get('dt', 0.1))
        self.declare_parameter('num_basis', default_params.get('num_basis', 200))
        self.declare_parameter('basis_width', default_params.get('basis_width', 1.0))
        # The ONLY weight-fitting regularisation: the tie-breaker of the
        # position-space least squares, relative to mean(diag(P^T P)). It is not
        # optional -- the basis is over-complete, so without it each demo gets an
        # arbitrary member of an infinite solution set and sigma_w is meaningless.
        # Replaces 'lwr_reg', which went with the inverse-dynamics fitting route.
        self.declare_parameter('ridge_reg', float(default_params.get('ridge_reg', 1e-2)))
        self.declare_parameter('cov_shrinkage', float(default_params.get('cov_shrinkage', 0.1)))
        self.declare_parameter('cov_floor', float(default_params.get('cov_floor', 1e-8)))
        # sample = shape variability around empirical aligned-demo weight mean.
        # dba = covariance around DBA nominal weights. both computes/saves both,
        # with active sigma_w sample-centered.
        self.declare_parameter('covariance_center', default_params.get('covariance_center', 'dba'))
        self.declare_parameter('arm', default_params.get('arm', 'right'))
        self.declare_parameter('demo_dir', default_params.get('demo_dir', ''))
        self.declare_parameter('n_jobs', default_params.get('n_jobs', 1))
        self.declare_parameter('dtw_window', default_params.get('dtw_window', 0))
        # Trim the variable-length leading static "dwell" segment (e.g. holding
        # the tool before reaching) from each demo BEFORE DTW/DBA/derivatives.
        # See prodmp_extractor.trim_leading_dwell for why this must happen first.
        self.declare_parameter('trim_dwell', default_params.get('trim_dwell', True))
        self.declare_parameter('dwell_speed_threshold',
                               float(default_params.get('dwell_speed_threshold', 0.005)))
        self.declare_parameter('dwell_min_hold',
                               float(default_params.get('dwell_min_hold', 0.15)))
        # Silent synthetic-data fallback control (handoff Section 8.5 "Disable
        # silent synthetic fallback"). When allow_synthetic_fallback is false
        # (the recommended production setting for a real left-handover
        # dataset), fewer than minimum_real_demonstrations recorded demos
        # raises RuntimeError and no .npz is written, instead of silently
        # training and saving a fake, non-recorded trajectory. Defaults to
        # true (allow_synthetic_fallback) to preserve prior behavior for
        # existing single-arm / bring-up workflows that relied on the
        # synthetic fallback.
        self.declare_parameter('allow_synthetic_fallback',
                               bool(default_params.get('allow_synthetic_fallback', True)))
        self.declare_parameter('minimum_real_demonstrations',
                               int(default_params.get('minimum_real_demonstrations', 3)))
        
        # expanduser() defensively: "-p data_dir:=~/foo" is NOT expanded by bash
        # (tilde expansion only applies at the start of a shell word, and here
        # the word starts with "data_dir:="), so a literal "~" would otherwise
        # reach os.path.exists()/os.makedirs()/glob() unexpanded and silently
        # fail to match any files.
        self.data_dir = os.path.expanduser(
            self.get_parameter('data_dir').get_parameter_value().string_value)
        self.output_filename = self.get_parameter('output_filename').get_parameter_value().string_value
        self.alpha_val = self.get_parameter('alpha_z').get_parameter_value().double_value
        self.alpha_s_val = self.get_parameter('alpha_s').get_parameter_value().double_value
        self.dt_val = self.get_parameter('dt').get_parameter_value().double_value
        self.NUM_BASIS = self.get_parameter('num_basis').get_parameter_value().integer_value
        self.overlap = self.get_parameter('basis_width').get_parameter_value().double_value
        self.ridge_reg = self.get_parameter('ridge_reg').get_parameter_value().double_value
        self.cov_shrinkage = self.get_parameter('cov_shrinkage').get_parameter_value().double_value
        self.cov_floor = self.get_parameter('cov_floor').get_parameter_value().double_value
        self.covariance_center = self.get_parameter('covariance_center').get_parameter_value().string_value
        self.arm = self.get_parameter('arm').get_parameter_value().string_value
        self.demo_dir = os.path.expanduser(
            self.get_parameter('demo_dir').get_parameter_value().string_value)
        self.n_jobs = self.get_parameter('n_jobs').get_parameter_value().integer_value
        self.dtw_window = self.get_parameter('dtw_window').get_parameter_value().integer_value
        self.trim_dwell = self.get_parameter('trim_dwell').get_parameter_value().bool_value
        self.dwell_speed_threshold = self.get_parameter('dwell_speed_threshold').get_parameter_value().double_value
        self.dwell_min_hold = self.get_parameter('dwell_min_hold').get_parameter_value().double_value
        self.allow_synthetic_fallback = self.get_parameter(
            'allow_synthetic_fallback').get_parameter_value().bool_value
        self.minimum_real_demonstrations = self.get_parameter(
            'minimum_real_demonstrations').get_parameter_value().integer_value

        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            self.get_logger().info(f"Created data directory: {self.data_dir}")

        self.extractor = ProDMPExtractor(
            alpha_z=self.alpha_val,
            alpha_s=self.alpha_s_val,
            dt=self.dt_val,
            ridge_reg=self.ridge_reg,
            cov_shrinkage=self.cov_shrinkage,
            cov_floor=self.cov_floor,
            covariance_center=self.covariance_center,
        )
        self.get_logger().info(
            f"ProDMP Extractor initialized with alpha_z={self.alpha_val}, "
            f"alpha_s={self.alpha_s_val}, ridge_reg={self.ridge_reg:.3e}, "
            f"covariance_center={self.covariance_center}")

    def execute_extraction_pipeline(self):
        try:
            demo_dir = self.demo_dir if self.demo_dir else os.path.join(self.data_dir, 'bimanual_demos')
            result = load_demonstrations_from_csv(demo_dir, arm=self.arm, load_orientation=True)
            dataset, taus, ori_dataset = result
            if len(dataset) >= self.minimum_real_demonstrations:
                self.get_logger().info(
                    f"Loaded {len(dataset)} recorded '{self.arm}' demonstrations from {demo_dir}.")
            elif not self.allow_synthetic_fallback:
                # Handoff Section 8.5: fail loudly instead of silently training
                # and saving a fake, non-recorded trajectory. No .npz is
                # written; the extraction pipeline raises and the caller
                # (execute_extraction_pipeline's exception handler below) logs
                # and re-raises so this is visible in any calling script/CI.
                raise RuntimeError(
                    f"Found only {len(dataset)} recorded '{self.arm}' demonstrations in "
                    f"{demo_dir}, below minimum_real_demonstrations="
                    f"{self.minimum_real_demonstrations} and allow_synthetic_fallback is "
                    "false. Refusing to train/save a production model from synthetic "
                    "data. Record more real demonstrations (see "
                    "prodmp_processing/data_recorder_node.py) or set "
                    "allow_synthetic_fallback:=true explicitly for bring-up/testing.")
            else:
                self.get_logger().warn(
                    f"Found only {len(dataset)} recorded demos in {demo_dir} "
                    f"(minimum_real_demonstrations={self.minimum_real_demonstrations}); "
                    "falling back to the synthetic generator "
                    "(allow_synthetic_fallback=true).")
                dataset, taus = generate_human_like_dataset(
                    num_demos=6, start_pt=np.array([0., 0., 0.]), goal_pt=np.array([1.0, 1.0, 1.0]))
                ori_dataset = None

            # Check if orientation data is available for all demos
            has_orientation = (ori_dataset is not None and
                               len(ori_dataset) == len(dataset) and
                               all(q is not None for q in ori_dataset))

            if self.trim_dwell:
                self.get_logger().info('Trimming leading static dwell segment per demo...')
                dataset, taus, trim_report = trim_leading_dwell(
                    dataset, taus,
                    speed_threshold=self.dwell_speed_threshold,
                    min_hold=self.dwell_min_hold, verbose=True)
                # Also trim orientation data to match position trimming
                if has_orientation:
                    trimmed_ori = []
                    for k, report_entry in enumerate(trim_report):
                        onset_idx = report_entry["onset_index"]
                        trimmed_ori.append(ori_dataset[k][onset_idx:])
                    ori_dataset = trimmed_ori

            self.get_logger().info('Applying spatial filtering (Savitzky-Golay)...')
            cleaned_dataset = self.extractor.preprocess_dataset(dataset)
            
            self.get_logger().info('Running Dynamic Time Warping (DTW) & DBA...')
            barycenter, tau_avg = self.extractor.run_dba(
                cleaned_dataset, taus, max_iter=20, epsilon=1e-5,
                dtw_window=(self.dtw_window or None), n_jobs=self.n_jobs)
            
            self.get_logger().info("\n4. PATH 1: Training Nominal DMP on DBA Barycenter...")
            mu_w, s_phase_nom, f_avg, t_nom, tau_padded = self.extractor.extract_mean_weight_dba(
                barycenter, tau_avg, self.NUM_BASIS, self.overlap)
    
            print("5. PATH 2: Extracting covariance from DTW-aligned demo weights...")
            sigma_w, raw_weights, cov_diag = self.extractor.extract_covariance_raw_data(
                cleaned_dataset, taus, barycenter, mu_w, self.NUM_BASIS, self.overlap)

            # ----- Orientation DMP extraction (parallel 3-DOF system) -----
            orientation_data = None
            ori_cov_diag = None
            if has_orientation:
                self.get_logger().info(
                    'Orientation data available: extracting orientation DMP '
                    '(rotation-vector representation)...')
                # Step 1: Ensure quaternion continuity and convert to relative
                # rotation vectors per demo (relative to each demo's q0).
                ori_rotvec_dataset = []
                q0s = []
                for k, quats_k in enumerate(ori_dataset):
                    quats_k = ensure_quaternion_continuity(quats_k)
                    rotvecs_k, q0_k = quaternions_to_relative_rotvec(quats_k)
                    # Build a (t, y_ori) tuple using the same time vector as position
                    t_k = dataset[k][0]
                    # After trimming, lengths should match; defensive slice
                    n_min = min(len(t_k), len(rotvecs_k))
                    ori_rotvec_dataset.append((t_k[:n_min], rotvecs_k[:n_min]))
                    q0s.append(q0_k)

                # Step 2: Use average q0 across demos as the nominal reference
                # frame for orientation (average quaternion via normalized mean).
                q0_stack = np.array(q0s)
                q0_mean = q0_stack.mean(axis=0)
                q0_nom = q0_mean / (np.linalg.norm(q0_mean) + 1e-12)

                # Re-express all orientation demos relative to q0_nom for
                # consistency (so the learned DMP lives in one common frame).
                ori_rotvec_dataset_common = []
                for k, quats_k in enumerate(ori_dataset):
                    quats_k = ensure_quaternion_continuity(quats_k)
                    # Re-compute relative to q0_nom
                    q0_inv = _quat_conjugate(q0_nom)
                    t_k = dataset[k][0]
                    n_min = min(len(t_k), len(quats_k))
                    rotvecs_common = np.zeros((n_min, 3))
                    for i in range(n_min):
                        q_rel = _quat_multiply(q0_inv, quats_k[i])
                        rotvecs_common[i] = _quat_to_rotvec(q_rel)
                    ori_rotvec_dataset_common.append((t_k[:n_min], rotvecs_common))

                # Step 3: Preprocess (Savitzky-Golay smoothing) the rotation
                # vector trajectories the same way as position.
                cleaned_ori = self.extractor.preprocess_dataset(ori_rotvec_dataset_common)

                # Step 4: Run DBA on orientation rotation-vector trajectories.
                self.get_logger().info(
                    'Running DTW/DBA on orientation (rotation-vector) data...')
                barycenter_ori, tau_avg_ori = self.extractor.run_dba(
                    cleaned_ori, taus, max_iter=20, epsilon=1e-5,
                    dtw_window=(self.dtw_window or None), n_jobs=self.n_jobs)

                # Step 5: Extract nominal orientation weights on the DBA barycenter.
                self.get_logger().info(
                    'Extracting orientation DMP weights from DBA barycenter...')
                mu_w_ori, s_phase_ori, _, _, tau_padded_ori = \
                    self.extractor.extract_mean_weight_dba(
                        barycenter_ori, tau_avg_ori, self.NUM_BASIS, self.overlap)

                # Step 6: Extract orientation covariance from aligned demo weights.
                self.get_logger().info(
                    'Extracting orientation covariance from aligned demos...')
                # NOTE: this is the SECOND call on the same extractor. Its
                # diagnostics are captured in their own variable and saved under
                # '*_ori' names; they used to overwrite the position diagnostics
                # on the shared instance, which corrupted every saved model's
                # sigma_w_sample_centered / sigma_w_dba_centered /
                # aligned_trajectories with orientation data.
                sigma_w_ori, raw_weights_ori, ori_cov_diag = \
                    self.extractor.extract_covariance_raw_data(
                        cleaned_ori, taus, barycenter_ori, mu_w_ori,
                        self.NUM_BASIS, self.overlap)

                # The goal rotation vector is the last point of the barycenter
                g_ori_nom = barycenter_ori[-1].copy()

                orientation_data = {
                    'mu_w_ori': mu_w_ori,
                    'sigma_w_ori': sigma_w_ori,
                    'q0_nom': q0_nom,
                    'g_ori_nom': g_ori_nom,
                    'barycenter_ori': barycenter_ori,
                    'raw_weights_ori': raw_weights_ori,
                }
                self.get_logger().info(
                    f'Orientation DMP extracted: q0_nom={np.round(q0_nom, 4)}, '
                    f'g_ori_nom (rotvec)={np.round(g_ori_nom, 4)} '
                    f'(norm={np.linalg.norm(g_ori_nom)*180.0/np.pi:.1f} deg)')
            else:
                self.get_logger().info(
                    'No orientation data found in demos; skipping orientation DMP.')

            # Save under a per-arm subfolder: <data_dir>/<arm>/<output_filename>_<arm>.npz.
            # prodmp_reference_generator.py loads from this same layout.
            arm_dir = os.path.join(self.data_dir, self.arm)
            if not os.path.exists(arm_dir):
                os.makedirs(arm_dir)
            save_path = os.path.join(arm_dir, f"{self.output_filename}_{self.arm}")

            self.get_logger().info('Saving data to .npz format...')
            nominal_pts = (barycenter[0, :], barycenter[-1, :])
            self.extractor.save_dataset(save_path, barycenter, s_phase_nom, tau_padded,
                           nominal_pts, mu_w, sigma_w, raw_weights, taus, cleaned_dataset,
                           orientation_data=orientation_data,
                           covariance_diagnostics=cov_diag,
                           orientation_diagnostics=ori_cov_diag)
            
            self.get_logger().info(f"SUCCESS: Extraction complete. Saved to {save_path}.npz")

        except Exception as e:
            self.get_logger().error(f"FAILED: Extraction error: {str(e)}")
            raise e


def main(args=None):
    rclpy.init(args=args)
    node = OfflineExtractorNode()
    node.execute_extraction_pipeline()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
