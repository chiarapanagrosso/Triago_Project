from setuptools import find_packages, setup
import os
from glob import glob
package_name = 'prodmp_processing'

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
        (os.path.join('share', package_name, 'data', 'left'), glob('data/left/*.npz')),
        (os.path.join('share', package_name, 'data', 'right'), glob('data/right/*.npz')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chiara Panagrosso',
    maintainer_email='chiara.panagrosso@irisa.fr',
    description='Records demonstrations, extracts ProDMP models and generates generalized shared-autonomy references.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'extractor_node = prodmp_processing.extractor_node:main',
            'prodmp_reference_generator = prodmp_processing.prodmp_reference_generator_active_visibility:main',
            'prodmp_visualizer = prodmp_processing.prodmp_visualizer:main',
            'validate_prodmp_extraction = prodmp_processing.validate_prodmp_extraction:main',
            'data_recorder_node = prodmp_processing.data_recorder_node:main',
        ],
    },
)
