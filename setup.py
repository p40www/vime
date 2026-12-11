import os
import platform
import shutil
import sys

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


def _fetch_requirements(path):
    with open(path) as fd:
        return [r.strip() for r in fd.readlines() if r.strip() and not r.startswith("#")]


# Mooncake-style target selection: one source tree, two distributions.
#   VIME_TARGET_DEVICE=gpu -> "vime"      (GPU)
#   VIME_TARGET_DEVICE=npu -> "vime-npu"  (NPU)
DEVICE = os.getenv("VIME_TARGET_DEVICE", "gpu").strip().lower()
if DEVICE not in {"gpu", "npu"}:
    raise SystemExit(f"VIME_TARGET_DEVICE must be 'gpu' or 'npu', got {DEVICE!r}")

NAME = "vime" if DEVICE == "gpu" else "vime-npu"

# NPU-only plugin packages; dropped from the GPU distribution.
_NPU_ONLY_PACKAGES = ("vime_plugins.ascend",)


def _selected_packages():
    packages = find_packages(include=["vime*", "vime_plugins*"])
    if DEVICE == "gpu":
        packages = [
            p
            for p in packages
            if not any(p == n or p.startswith(n + ".") for n in _NPU_ONLY_PACKAGES)
        ]
    return packages


# Custom wheel class to modify the wheel name
class bdist_wheel(_bdist_wheel):
    def finalize_options(self):
        _bdist_wheel.finalize_options(self)
        self.root_is_pure = False

    def get_tag(self):
        python_version = f"cp{sys.version_info.major}{sys.version_info.minor}"
        abi_tag = f"{python_version}"

        if platform.system() == "Linux":
            machine = platform.machine()
            if machine == "x86_64":
                platform_tag = "manylinux1_x86_64"
            elif machine in ("aarch64", "arm64"):
                platform_tag = "manylinux_2_28_aarch64"
            else:
                platform_tag = _bdist_wheel.get_tag(self)[2]
        else:
            platform_tag = platform.system().lower()

        return python_version, abi_tag, platform_tag


class build_py_platform(build_py):
    """Strip NPU-only packages from the GPU build.

    ``include_package_data`` may copy files under these directories as package
    data, so removing ``build/lib/<pkg>`` after the build makes the drop robust.
    """

    def run(self):
        super().run()
        if DEVICE == "gpu":
            for package in _NPU_ONLY_PACKAGES:
                path = os.path.join(self.build_lib, *package.split("."))
                shutil.rmtree(path, ignore_errors=True)


# Setup configuration
setup(
    author="slime Team",
    name=NAME,
    version="0.4.0",
    packages=_selected_packages(),
    include_package_data=True,
    install_requires=_fetch_requirements("requirements.txt"),
    extras_require={},
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Environment :: GPU :: NVIDIA CUDA",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
    cmdclass={"bdist_wheel": bdist_wheel, "build_py": build_py_platform},
)
