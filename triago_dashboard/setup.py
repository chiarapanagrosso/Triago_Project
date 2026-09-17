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
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'live_plotter = triago_dashboard.live_plotter:main',
            'static_plotter = triago_dashboard.static_plotter:main',
            'static_plotter_no_target = triago_dashboard.static_plotter_no_target:main',
            'wls_metrics_plotter = triago_dashboard.wls_metrics_plotter:main',
            'vision_static_plotter = triago_dashboard.vision_static_plotter:main',
        ],
    },
)
