import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'triago_dashboard'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chiara Panagrosso',
    maintainer_email='chiara.panagrosso@irisa.fr',
    description='Live and offline plotting tools for control, perception and shared-autonomy experiments.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'live_plotter = triago_dashboard.live_plotter:main',
            'static_plotter = triago_dashboard.static_plotter:main',
            'wls_metrics_plotter = triago_dashboard.wls_metrics_plotter:main',
            'vision_static_plotter = triago_dashboard.vision_static_plotter:main',
        ],
    },
)
