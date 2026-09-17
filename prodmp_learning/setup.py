from setuptools import find_packages, setup

package_name = 'prodmp_learning'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chiara Panagrosso',
    maintainer_email='chiara.panagrosso@gmail.com',
    description='ProDMP learned from demonstrations, with rotation-based spatial scaling.',
    license='TODO: choose a license',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'validation_plotter = prodmp_learning.tools.validation_plotter:main',
            'extract_model = prodmp_learning.tools.extract_model:main',
            'demo_recorder = prodmp_learning.nodes.demo_recorder_node:main',
            'reference_node = prodmp_learning.nodes.reference_node:main',
        ],
    },
)
