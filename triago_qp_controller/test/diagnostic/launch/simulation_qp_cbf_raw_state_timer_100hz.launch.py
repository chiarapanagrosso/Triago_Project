"""Run the diagnostic QP from a 100 Hz timer using only raw actual state.

This was the winning experiment: production's qp_controller.cpp now always
runs this way (a control_timer_-driven loop reading raw /joint_states
directly into v_current_, no synthetic state, prediction, integration,
correction, or blending), so simulation.launch.py needs no diagnostic
executable or extra arguments to reproduce it -- just run it plain.

ARCHIVED -- NOT RUNNABLE AS-IS: this wrapper predates that consolidation. It
calls simulation.launch.py's generate_launch_description() with executable-
selection keyword arguments (qp_executable, cbf_executable, diagnostic_mode,
timer_driven_qp_test, ...) that no longer exist now that
simulation.launch.py takes no arguments. Kept under test/diagnostic/ as the
historical record of the validated result.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def generate_launch_description():
    standard_path = Path(__file__).with_name('simulation.launch.py')
    spec = spec_from_file_location('triago_standard_simulation_launch', standard_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load standard simulation launch: {standard_path}')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description(
        qp_executable='qp_controller_diagnostic_node',
        cbf_executable='test1_cbf_diagnostic',
        diagnostic_mode=True,
        direct_velocity_test=False,
        open_loop_internal_state_test=False,
        timer_driven_qp_test=True,
    )
