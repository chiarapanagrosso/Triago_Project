"""Opt-in aligned QP/CBF diagnostic simulation.

ARCHIVED -- NOT RUNNABLE AS-IS: this wrapper predates the single-velocity-
source consolidation of the production controller/CBF. It calls
simulation.launch.py's generate_launch_description() with executable-
selection keyword arguments (qp_executable, cbf_executable, diagnostic_mode,
...) that no longer exist now that production has exactly one velocity
source and simulation.launch.py takes no arguments. Kept under
test/diagnostic/ for historical reference only.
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
    )
