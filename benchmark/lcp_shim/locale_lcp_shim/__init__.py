"""The lcptools shim for the benchmark's LCP chunking.

Installing this package (the project's `lcp` extra) compiles lcp_shim.c with
lcptools into liblcpshim.so, next to this file. The Python API over it lives in
benchmark/src/lcp.py; this package only carries the library and how to build it.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
