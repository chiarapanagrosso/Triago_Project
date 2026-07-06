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
    trim_leading_dwell)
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
        self.declare_parameter('solver', default_params.get('solver', 'lwr'))
        self.declare_parameter('dt', default_params.get('dt', 0.1))
        self.declare_parameter('num_basis', default_params.get('num_basis', 200))
        self.declare_parameter('basis_width', default_params.get('basis_width', 1.0))
        self.declare_parameter('weight_reg', float(default_params.get('weight_reg', 1e-2)))
        self.declare_parameter('lwr_reg', float(default_params.get('lwr_reg', default_params.get('weight_reg', 1e-2))))
        self.declare_parameter('cov_shrinkage', float(default_params.get('cov_shrinkage', 0.1)))
        self.declare_parameter('cov_floor', float(default_params.get('cov_floor', 1e-8)))
        # sample = shape variability around empirical aligned-demo weight mean.
        # dba = covariance around DBA nominal weights. both computes/saves both,
        # with active sigma_w sample-centered.
        self.declare_parameter('covariance_center', default_params.get('covariance_center', 'sample'))
        self.declare_parameter('arm', default_params.get('arm', 'left'))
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
        self.solver = self.get_parameter('solver').get_parameter_value().string_value
        self.dt_val = self.get_parameter('dt').get_parameter_value().double_value
        self.NUM_BASIS = self.get_parameter('num_basis').get_parameter_value().integer_value
        self.overlap = self.get_parameter('basis_width').get_parameter_value().double_value
        self.weight_reg = self.get_parameter('weight_reg').get_parameter_value().double_value
        self.lwr_reg = self.get_parameter('lwr_reg').get_parameter_value().double_value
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

        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            self.get_logger().info(f"Created data directory: {self.data_dir}")

        self.extractor = ProDMPExtractor(
            alpha_z=self.alpha_val,
            alpha_s=self.alpha_s_val,
            dt=self.dt_val,
            solver=self.solver,
            weight_reg=self.weight_reg,
            lwr_reg=self.lwr_reg,
            cov_shrinkage=self.cov_shrinkage,
            cov_floor=self.cov_floor,
            covariance_center=self.covariance_center,
        )
        self.get_logger().info(
            f"ProDMP Extractor initialized with alpha_z={self.alpha_val}, "
            f"alpha_s={self.alpha_s_val}, solver={self.solver}, "
            f"weight_reg={self.weight_reg:.3e}, lwr_reg={self.lwr_reg:.3e}, "
            f"covariance_center={self.covariance_center}")

    def execute_extraction_pipeline(self):
        try:
            demo_dir = self.demo_dir if self.demo_dir else os.path.join(self.data_dir, 'bimanual_demos')
            dataset, taus = load_demonstrations_from_csv(demo_dir, arm=self.arm)
            if len(dataset) >= 3:
                self.get_logger().info(
                    f"Loaded {len(dataset)} recorded '{self.arm}' demonstrations from {demo_dir}.")
            else:
                self.get_logger().warn(
                    f"Found only {len(dataset)} recorded demos in {demo_dir}; "
                    "falling back to the synthetic generator.")
                dataset, taus = generate_human_like_dataset(
                    num_demos=6, start_pt=np.array([0., 0., 0.]), goal_pt=np.array([1.0, 1.0, 1.0]))

            if self.trim_dwell:
                self.get_logger().info('Trimming leading static dwell segment per demo...')
                dataset, taus, _ = trim_leading_dwell(
                    dataset, taus,
                    speed_threshold=self.dwell_speed_threshold,
                    min_hold=self.dwell_min_hold, verbose=True)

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
            sigma_w, raw_weights = self.extractor.extract_covariance_raw_data(
                cleaned_dataset, taus, barycenter, mu_w, self.NUM_BASIS, self.overlap)
            # Save under a per-arm subfolder: <data_dir>/<arm>/<output_filename>_<arm>.npz.
            # prodmp_reference_generator.py loads from this same layout.
            arm_dir = os.path.join(self.data_dir, self.arm)
            if not os.path.exists(arm_dir):
                os.makedirs(arm_dir)
            save_path = os.path.join(arm_dir, f"{self.output_filename}_{self.arm}")

            self.get_logger().info('Saving data to .npz format...')
            nominal_pts = (barycenter[0, :], barycenter[-1, :])
            self.extractor.save_dataset(save_path, barycenter, s_phase_nom, tau_padded, 
                           nominal_pts, mu_w, sigma_w, raw_weights, taus, cleaned_dataset)
            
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
