"""Static integration contracts for the real RGB-D handover launch."""

import importlib.util
from pathlib import Path
import zipfile

from launch import LaunchContext
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetLaunchConfiguration,
)
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml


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


def test_prodmp_launch_installs_and_routes_every_world_model() -> None:
    launch = _text('prodmp_processing/launch/prodmp_reference.launch.py')
    arbitrator_launch = _text(
        'shared_autonomy_arbitrator/launch/arbitrator.launch.py')
    robot_launch = _text('triago_teleop_arms/launch/teleop_arms_robot.launch.py')
    setup = _text('prodmp_processing/setup.py')

    assert launch.count('"model_dir": model_dir') == 2      # giver and receiver
    assert '"model_dir": LaunchConfiguration("model_dir")' in arbitrator_launch
    assert robot_launch.count("'model_dir': robot_model_dir") == 2
    assert "'data', 'tutorial')" in robot_launch
    assert "glob('data/*/*/prodmp_model_*.npz')" in setup
    required_arrays = {'mu.npy', 'sigma.npy', 'reference_quat.npy', 'y0_d.npy'}
    for world in ('shield_world', 'rack_world', 'tutorial'):
        for arm in ('left', 'right'):
            model = (WORKSPACE_SRC / 'prodmp_processing/data' / world / arm
                     / f'prodmp_model_{arm}.npz')
            assert model.is_file(), model
            with zipfile.ZipFile(model) as archive:
                assert required_arrays <= set(archive.namelist())


# Launch argument / node parameter -> the teleop config key holding the same
# physical standoff, used by target_manager's grasp module.
PREGRASP_KEYS = {
    'pregrasp_distance_m': 'grasp_module.pregrasp_distance_m',
    'top_down_pregrasp_distance_m': 'grasp_module.top_down_pregrasp_distance_m',
    'pregrasp_height_offset_m': 'grasp_module.pregrasp_height_offset_m',
}


def _launch_module(file_name: str):
    path = WORKSPACE_SRC / 'triago_teleop_arms' / 'launch' / file_name
    spec = importlib.util.spec_from_file_location(path.stem.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grasp_config(file_name: str) -> dict:
    params = yaml.safe_load(_text(f'triago_teleop_arms/config/{file_name}'))
    params = params['/**']['ros__parameters']
    return {name: float(params[key]) for name, key in PREGRASP_KEYS.items()}


def _forwarded_pregrasp_values(actions, context) -> list:
    """(consumer, name, value) for every pregrasp value the actions pass on:
    launch arguments of the ProDMP generator include, and parameters of the
    handover coordinator node."""
    found = []
    for action in actions:
        if isinstance(action, IncludeLaunchDescription):
            arguments = dict(action.launch_arguments)
            if 'arm' not in arguments:  # only prodmp_reference.launch.py takes arm:=
                continue
            for name, value in arguments.items():
                if name in PREGRASP_KEYS:
                    value = perform_substitutions(
                        context, normalize_to_list_of_substitutions(value))
                    found.append(('generator', name, float(value)))
        elif isinstance(action, Node):
            if action.node_executable != 'handover_task_coordinator':
                continue
            for params in evaluate_parameters(context, action._Node__parameters):
                for name, value in params.items():
                    if name in PREGRASP_KEYS:
                        found.append(('coordinator', name, float(value)))
    return found


def _check_against_config(found, config, where) -> None:
    consumers = {consumer for consumer, _, _ in found}
    assert consumers == {'generator', 'coordinator'}, (where, found)
    for consumer in consumers:
        names = {name for c, name, _ in found if c == consumer}
        assert 'pregrasp_distance_m' in names, (where, consumer, found)
    for consumer, name, value in found:
        assert value == pytest.approx(config[name]), (where, consumer, name, value, config[name])


@pytest.mark.parametrize('world', ['tutorial', 'shield_world', 'rack_world'])
def test_sim_launch_forwards_the_teleop_config_pregrasp_values(world) -> None:
    module = _launch_module('teleop_arms_sim.launch.py')
    module._model_dir = lambda _world, arm: f'/share/data/{_world}'
    actions = module._assistance_actions(
        {'guidance_mode': 'blending_only', 'guidance_renderer': 'impedance'}, world)
    found = _forwarded_pregrasp_values(actions, LaunchContext())
    _check_against_config(found, _grasp_config('teleop_sim.yaml'), world)
    if world != 'rack_world':  # the top-down giver also needs the top-down values
        _check_top_down_generator_values(found)


def _robot_launch_found(**arguments) -> list:
    """Pregrasp values the robot launch forwards, after applying its argument
    defaults (overridden by `arguments`) and its OpaqueFunctions in order."""
    description = _launch_module('teleop_arms_robot.launch.py').generate_launch_description()
    context = LaunchContext()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument) and entity.default_value:
            context.launch_configurations[entity.name] = perform_substitutions(
                context, entity.default_value)
    context.launch_configurations.update(arguments)
    for entity in description.entities:
        if isinstance(entity, OpaqueFunction):
            for action in entity.execute(context) or []:
                if isinstance(action, SetLaunchConfiguration):
                    action.execute(context)
    return _forwarded_pregrasp_values(description.entities, context)


def _check_top_down_generator_values(found) -> None:
    names = {name for c, name, _ in found if c == 'generator'}
    assert {'top_down_pregrasp_distance_m', 'pregrasp_height_offset_m'} <= names, found


def test_robot_launch_forwards_the_teleop_config_pregrasp_values() -> None:
    found = _robot_launch_found()
    _check_against_config(found, _grasp_config('teleop_robot.yaml'), 'robot')
    _check_top_down_generator_values(found)  # the real robot picks a box top-down


def test_robot_launch_reads_the_height_offset_from_the_given_config(tmp_path) -> None:
    params = yaml.safe_load(_text('triago_teleop_arms/config/teleop_robot.yaml'))
    params['/**']['ros__parameters']['grasp_module.pregrasp_height_offset_m'] = 0.08
    config = tmp_path / 'teleop_robot.yaml'
    config.write_text(yaml.safe_dump(params), encoding='utf-8')
    found = _robot_launch_found(config=str(config))
    assert ('generator', 'pregrasp_height_offset_m', 0.08) in found, found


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
