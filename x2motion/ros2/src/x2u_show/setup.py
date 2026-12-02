from glob import glob

from setuptools import find_packages, setup

package_name = "x2u_show"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml") + glob("config/*.xml")),
    ],
    install_requires=["setuptools", "numpy"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="x2motion",
    maintainer_email="noreply@example.com",
    description="The live show's compute end and sim end over ROS2",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "sim_node = x2u_show.sim_node:main",
            "compute_node = x2u_show.compute_node:main",
        ],
    },
)
