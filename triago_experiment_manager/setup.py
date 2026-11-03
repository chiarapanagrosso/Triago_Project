import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'triago_experiment_manager'

setup(
    name=package_name,
    version='0.6.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, [
            'package.xml',
            'README.md',
            'SEQUENCE_GRID.md',
            'EXPERIMENT_RECORDING.md',
            'EXPERIMENT_ARCHITECTURE_AND_METRICS.md',
        ]),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=[
        'setuptools',
        'PyYAML',
        'qrcode>=7.4',
    ],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description=(
        'Experiment session manager: Williams Latin-square scheduling, rosbag '
        'recording, QR links to the Google Forms questionnaires, ranking and '
        'participant reports, plus offline trial analysis.'
    ),
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'experiment_manager = triago_experiment_manager.experiment_manager_qr:main',
            'analyze_trial = triago_experiment_manager.analyze_trial:main',
        ],
    },
)
