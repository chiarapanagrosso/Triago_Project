from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'shared_autonomy_arbitrator'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chiara Panagrosso',
    maintainer_email='chiara.panagrosso@irisa.fr',
    description='Adaptive confidence-based shared-control arbitration module.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arbitrator_node = shared_autonomy_arbitrator.visible_policy_field_arbitrator:main',
            'live_plotter_shared_autonomy = shared_autonomy_arbitrator.live_plotter_shared_autonomy:main',
            'live_plotter_confidence_stiffness = shared_autonomy_arbitrator.live_plotter_confidence_stiffness:main',
            'live_plotter_canonical_phase = shared_autonomy_arbitrator.live_plotter_canonical_phase:main',
            'live_plotter_torque_diagnostic = shared_autonomy_arbitrator.live_plotter_torque_diagnostic:main',
            'live_plotter_blending_validation = shared_autonomy_arbitrator.live_plotter_blending_validation:main',
            'live_plotter_confidence_debug = shared_autonomy_arbitrator.live_plotter_confidence_debug:main',
        ],
    },
)
