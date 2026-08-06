import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'triago_experiment_manager'

setup(
    name=package_name,
    version='0.5.3',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, [
            'package.xml',
            'README.md',
            'GUI_VARIANTS.md',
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
        'qrcode[pil]>=7.4',
        'google-api-python-client>=2.100',
        'google-auth-httplib2>=0.2',
        'google-auth-oauthlib>=1.1',
    ],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description=(
        'Local and Google Forms experiment GUIs with Latin-square, rosbag, '
        'questionnaire, iterative ranking, and participant reports.'
    ),
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'experiment_manager = triago_experiment_manager.experiment_manager_local_entry:main',
            'experiment_manager_local = triago_experiment_manager.experiment_manager_local_entry:main',
            'experiment_manager_google = triago_experiment_manager.experiment_manager_google_entry:main',
            'google_forms_inspect = triago_experiment_manager.google_forms_inspect:main',
        ],
    },
)
