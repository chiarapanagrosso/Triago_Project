"""Static integration contracts for the real RGB-D handover launch."""

from pathlib import Path
import zipfile


WORKSPACE_SRC = Path(__file__).resolve().parents[2]


def _text(relative_path: str) -> str:
    return (WORKSPACE_SRC / relative_path).read_text(encoding='utf-8')


def test_real_launch_starts_left_skill_and_snapshot_coordinator() -> None:
    launch = _text('triago_teleop_arms/launch/teleop_arms_robot.launch.py')
    setup = _text('triago_teleop_arms/setup.py')

    assert "'left_handover', default_value='false'" in launch
    assert "'both_arms': LaunchConfiguration('left_handover')" in launch
    assert "executable='handover_task_coordinator'" in launch
    assert "'snapshot_topic': '/perception/world_snapshot'" in launch
    assert "'pick_selection_mode': 'single_box'" in launch
    assert 'handover_task_coordinator_learned_orientation:main' in setup


def test_prodmp_launch_installs_and_routes_both_trained_models() -> None:
    launch = _text('prodmp_processing/launch/prodmp_reference.launch.py')
    arbitrator_launch = _text(
        'shared_autonomy_arbitrator/launch/arbitrator.launch.py')
    setup = _text('prodmp_processing/setup.py')

    assert '"data_dir": model_data_dir' in launch
    assert '"data_dir": prodmp_data_dir' in arbitrator_launch
    assert '"arbitrator_phase_topic": "/arbitrator/left/j_star"' in launch
    assert "glob('data/right/*.npz')" in setup
    assert "glob('data/left/*.npz')" in setup
    assert (
        WORKSPACE_SRC
        / 'prodmp_processing/data/right/prodmp_extracted_data_right.npz'
    ).is_file()
    left_model = (
        WORKSPACE_SRC
        / 'prodmp_processing/data/left/prodmp_extracted_data_left.npz')
    assert left_model.is_file()
    required_orientation_arrays = {
        'mu_w_ori.npy', 'sigma_w_ori.npy', 'q0_nom.npy',
        'g_ori_nom.npy', 'barycenter_ori.npy', 'raw_weights_ori.npy',
    }
    with zipfile.ZipFile(left_model) as archive:
        assert required_orientation_arrays <= set(archive.namelist())


def test_pregrasp_arguments_are_forwarded_to_every_target_consumer() -> None:
    sim_launch = _text(
        'triago_teleop_arms/launch/teleop_arms_sim.launch.py')
    robot_launch = _text(
        'triago_teleop_arms/launch/teleop_arms_robot.launch.py')
    prodmp_launch = _text(
        'prodmp_processing/launch/prodmp_reference.launch.py')

    for launch in (sim_launch, robot_launch):
        assert "'grasp_module.pregrasp_distance_m'" in launch
        assert "'grasp_module.top_down_pregrasp_distance_m'" in launch
        assert "'pregrasp_distance_m', default_value" not in launch
        assert "'top_down_pregrasp_distance_m', default_value" not in launch
        assert "'pregrasp_distance_m': '0.15'" in launch
        assert "'top_down_pregrasp_distance_m': '0.15'" in launch
        assert "'pregrasp_distance_m': 0.15" in launch
        assert "'top_down_pregrasp_distance_m': 0.15" in launch

    assert 'default_value="0.15"' in prodmp_launch
    assert '"grasp_goal.pregrasp_distance_m": ParameterValue(' in prodmp_launch
    assert (
        '"grasp_goal.top_down_pregrasp_distance_m":' in prodmp_launch)


def test_experiment_command_and_bag_profile_include_handover() -> None:
    command_builder = _text(
        'triago_experiment_manager/triago_experiment_manager/'
        'launch_command.py')
    sim_launch = _text(
        'triago_teleop_arms/launch/teleop_arms_sim.launch.py')
    topics = _text(
        'triago_experiment_manager/config/experiment_topics.yaml')

    assert "'teleop_device:=haption'" in command_builder
    assert "'haption_mode:=clutch'" in command_builder
    assert "'both_arms': 'true'" in sim_launch
    assert "executable='handover_task_coordinator'" in sim_launch
    assert '/perception/world_snapshot' in topics
    assert '/handover/held_object_pose' in topics
    assert '/handover/left_skill_ready' in topics
