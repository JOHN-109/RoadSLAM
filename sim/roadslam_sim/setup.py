import os
from glob import glob
from setuptools import find_packages, setup

package_name = "roadslam_sim"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.world")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.urdf")),
        (os.path.join("share", package_name, "materials", "scripts"),
         glob("materials/scripts/*.material")),
        (os.path.join("share", package_name, "materials", "textures"),
         glob("materials/textures/*.png")),
        (os.path.join("share", package_name, "tools"), glob("tools/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RoadSLAM Course Design",
    maintainer_email="student@example.com",
    description="Gazebo 走廊仿真 + MJPEG 桥接，供 Windows 端 RoadSLAM 程序使用",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "sim_bridge = roadslam_sim.sim_bridge:main",
            "virtual_test = roadslam_sim.virtual_test:main",
        ],
    },
)
