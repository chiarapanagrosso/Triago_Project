#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
import os
import yaml 

# Import your custom module
from prodmp_processing.prodmp_extractor import (
    ProDMPExtractor, generate_human_like_dataset, load_demonstrations_from_csv)
from ament_index_python.packages import get_package_share_directory


class OfflineExtractorNode(Node):
    def __init__(self):
        super().__init__('prodmp_offline_extractor')

        # 1. Find the default config file dynamically
        package_share_dir = get_package_share_directory('prodmp_processing')
        default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
        
        # 2. Parse the YAML file to extract defaults
        default_params = {}
        if os.path.exists(default_yaml_path):
            with open(default_yaml_path, 'r') as file:
                yaml_content = yaml.safe_load(file)
                try:
                    # Navigate the standard ROS 2 YAML structure: node_name -> ros__parameters
                    default_params = yaml_content['prodmp_offline_extractor']['ros__parameters']
                    self.get_logger().info(f"Loaded defaults from {default_yaml_path}")
                except KeyError:
                    self.get_logger().warn("YAML found, but missing 'prodmp_offline_extractor/ros__parameters'. Using hardcoded defaults.")
        else:
            self.get_logger().warn(f"Config file not found at {default_yaml_path}. Using hardcoded defaults.")

        # 3. Declare parameters with fallbacks from YAML
        self.declare_parameter('data_dir', default_params.get('data_dir', '/tmp/prodmp_data'))
        self.declare_parameter('filename_val', default_params.get('filename_val', 'prodmp_extracted_data'))
        # Defaults below match the cross-validated selection in
        # scripts/tune_prodmp_params.py / config/prodmp_params.yaml.
        self.declare_parameter('alpha_z', default_params.get('alpha_z', 30.0))
        self.declare_parameter('alpha_s', default_params.get('alpha_s', 1.5))
        self.declare_parameter('solver', default_params.get('solver', 'ridge'))  # 'ridge' or 'lwr'
        self.declare_parameter('dt', default_params.get('dt', 0.01))
        # With the well-conditioned RBF widths in prodmp_core and covariance
        # shrinkage (below), num_basis can be raised freely. Cross-validated tuning
        # finds 15 optimal for smooth reaching tasks (re-tune on real data).
        self.declare_parameter('num_basis', default_params.get('num_basis', 500))
        self.declare_parameter('basis_width', default_params.get('basis_width', 1.0))
        # Weight-covariance regularisation (M demos << K weights => raw sample cov is
        # singular). Ledoit-Wolf-style shrinkage toward a scaled identity.
        self.declare_parameter('cov_shrinkage', float(default_params.get('cov_shrinkage', 0.1)))
        self.declare_parameter('cov_floor', float(default_params.get('cov_floor', 1e-8)))
        # Arm to train ('left'/'right'/'head') and folder holding recorded demos.
        # Left and right arms are recorded and trained SEPARATELY.
        self.declare_parameter('arm', default_params.get('arm', 'left'))
        self.declare_parameter('demo_dir', default_params.get('demo_dir', ''))
        # DBA acceleration: parallel workers (needs joblib; -1 = all cores) and an
        # optional Sakoe-Chiba band in samples (0 = unconstrained).
        self.declare_parameter('n_jobs', default_params.get('n_jobs', 1))
        self.declare_parameter('dtw_window', default_params.get('dtw_window', 0))
        
        # 4. Fetch the final values
        self.data_dir = self.get_parameter('data_dir').get_parameter_value().string_value
        self.filename_val = self.get_parameter('filename_val').get_parameter_value().string_value
        self.alpha_val = self.get_parameter('alpha_z').get_parameter_value().double_value
        self.alpha_s_val = self.get_parameter('alpha_s').get_parameter_value().double_value
        self.solver = self.get_parameter('solver').get_parameter_value().string_value
        self.dt_val = self.get_parameter('dt').get_parameter_value().double_value
        self.NUM_BASIS = self.get_parameter('num_basis').get_parameter_value().integer_value
        self.overlap = self.get_parameter('basis_width').get_parameter_value().double_value
        self.cov_shrinkage = self.get_parameter('cov_shrinkage').get_parameter_value().double_value
        self.cov_floor = self.get_parameter('cov_floor').get_parameter_value().double_value
        self.arm = self.get_parameter('arm').get_parameter_value().string_value
        self.demo_dir = self.get_parameter('demo_dir').get_parameter_value().string_value
        self.n_jobs = self.get_parameter('n_jobs').get_parameter_value().integer_value
        self.dtw_window = self.get_parameter('dtw_window').get_parameter_value().integer_value
        # overlap_factor = self.get_parameter('basis_width').get_parameter_value().double_value

        # Ensure data directory exists
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            self.get_logger().info(f"Created data directory: {self.data_dir}")

        # Instantiate the Extractor Class
        self.extractor = ProDMPExtractor(alpha_z=self.alpha_val, alpha_s=self.alpha_s_val, dt=self.dt_val,
                                         solver=self.solver, cov_shrinkage=self.cov_shrinkage,
                                         cov_floor=self.cov_floor)
        self.get_logger().info(f"ProDMP Extractor initialized with alpha_z={self.alpha_val}, alpha_s={self.alpha_s_val}, solver={self.solver}")    

    def execute_extraction_pipeline(self):
        """
        Orchestrates the formal ProDMP extraction pipeline.
        """
        try:
            # Prefer real recorded demonstrations for the configured arm; fall back
            # to the synthetic generator only if too few real takes are available.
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
            
            self.get_logger().info('Applying spatial filtering (Savitzky-Golay)...')
            cleaned_dataset = self.extractor.preprocess_dataset(dataset)
            
            self.get_logger().info('Running Dynamic Time Warping (DTW) & DBA...')
            barycenter, tau_avg = self.extractor.run_dba(
                cleaned_dataset, taus, max_iter=20, epsilon=1e-5,
                dtw_window=(self.dtw_window or None), n_jobs=self.n_jobs)
            
            self.get_logger().info("\n4. PATH 1: Training Nominal DMP on DBA Barycenter...")
            mu_w, s_phase_nom, f_avg, t_nom, tau_padded = self.extractor.extract_mean_weight_dba(barycenter, tau_avg, self.NUM_BASIS, self.overlap)
    
            print("5. PATH 2: Extracting Variance from Raw Human Dynamics...")
            sigma_w, raw_weights = self.extractor.extract_covariance_raw_data(cleaned_dataset, taus, barycenter, mu_w, self.NUM_BASIS, self.overlap)
            save_path = os.path.join(self.data_dir, f"{self.filename_val}_{self.arm}")
            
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