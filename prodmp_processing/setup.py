from setuptools import find_packages, setup
import os
from glob import glob
package_name = 'prodmp_processing'


def _learning_model_data_files():
    """Per-world prodmp_learning models: data/<world>/<arm>/prodmp_learning_model_<arm>.npz
    installs to share/<pkg>/data/<world>/<arm>/ (the arbitrator's and the
    generator's learning_model_dir)."""
    entries = []
    for path in sorted(glob('data/*/*/prodmp_learning_model_*.npz')):
        world, arm = path.split(os.sep)[1:3]
        entries.append((os.path.join('share', package_name, 'data', world, arm), [path]))
    return entries

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'data'), glob('data/*.npz')),
        (os.path.join('share', package_name, 'data', 'right'),
         glob('data/right/*.npz')),
        (os.path.join('share', package_name, 'data', 'left'),
         glob('data/left/*.npz')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        *_learning_model_data_files(),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'extractor_node = prodmp_processing.extractor_node:main',
            'prodmp_reference_generator = prodmp_processing.prodmp_reference_generator_active_visibility:main',
            'data_recorder_node = prodmp_processing.data_recorder_node:main',
            'extract_model = prodmp_processing.tools.extract_model:main',
            'validation_plotter = prodmp_processing.tools.validation_plotter:main',
        ],
    },
)
