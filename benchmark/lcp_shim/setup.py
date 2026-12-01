"""Builds liblcpshim.so into the package at install time.

The library is loaded with ctypes, not imported, so it is not a Python
extension module: build_py compiles it straight into the package directory,
and the distribution is marked as platform-specific so the wheel is not
tagged as pure Python.

Environment:
    LCPTOOLS_SOURCE        build from this lcptools checkout instead of cloning
                           the pinned commit (for installs without network)
    LCPTOOLS_SOURCE_FORCE  set to 1 to accept a checkout at another commit
    CC                     C compiler (default: gcc, then cc, then clang)
"""

import importlib.util
import os
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = Path(__file__).resolve().parent
PACKAGE = "locale_lcp_shim"


def _builder():
    # Loaded by path: the package itself is not importable while it is being built.
    spec = importlib.util.spec_from_file_location(
        "_lcp_shim_builder", HERE / PACKAGE / "builder.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuildPyWithShim(build_py):
    def run(self):
        super().run()
        out_dir = Path(self.build_lib) / PACKAGE
        _builder().build(
            out_dir,
            source=os.environ.get("LCPTOOLS_SOURCE") or None,
            force=os.environ.get("LCPTOOLS_SOURCE_FORCE") == "1",
        )


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": BuildPyWithShim}, distclass=BinaryDistribution)
