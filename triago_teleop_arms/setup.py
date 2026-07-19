import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'triago_teleop_arms'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        # Diagnostic/utility scripts kept out of the main package source.
        # Installed into lib/<pkg> so `ros2 run triago_teleop_arms <script>.py` works.
        (os.path.join('lib', package_name), glob('scripts/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chiara Panagrosso',
    maintainer_email='chiara.panagrosso@irisa.fr',
    description='Haption, joypad, keyboard and RViz arm teleoperation with grasp and handover coordination.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'target_manager = triago_teleop_arms.scene_target_manager:main',
            'real_target_manager = triago_teleop_arms.real_scene_target_manager:main',
            'held_object_tracker = triago_teleop_arms.held_object_tracker:main',
            # The learned ProDMP terminal EE orientation, published by the
            # arbitrator at startup, selects the compatible lateral pregrasp.
            'handover_task_coordinator = triago_teleop_arms.handover_task_coordinator_learned_orientation:main',
        ],
    },
)
