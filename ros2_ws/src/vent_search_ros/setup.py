from glob import glob
from setuptools import setup

package_name = "vent_search_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hannah Roberts",
    description="Autonomous hydrothermal vent search as ROS 2 nodes",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_node = vent_search_ros.sim_node:main",
            "nav_node = vent_search_ros.nav_node:main",
            "search_node = vent_search_ros.search_node:main",
            "controller_node = vent_search_ros.controller_node:main",
        ],
    },
)
