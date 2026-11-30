"""Builds the optional C++17 core (prefixlab._ccache). Metadata is in pyproject.toml."""

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension("prefixlab._ccache", ["csrc/bindings.cpp"], include_dirs=["csrc"],
                          cxx_std=17, extra_compile_args=["-O3"]),
    ],
    cmdclass={"build_ext": build_ext},
)
