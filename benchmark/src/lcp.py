"""Locally consistent parsing (LCP) cores, via lcptools.

lcptools (https://github.com/BilkentCompGen/lcptools) is a C library with no
Python package, so the benchmark carries a small C shim (lcp_shim/), compiled
together with the lcptools sources into one shared object and loaded here with
ctypes. Nothing in this module is imported unless an index asks for LCP
chunking.

Two ways to get the shared object, both needing only git and a C compiler:

    uv sync --extra lcp           # installs it as a package, built on install
    uv run python -m src.lcp      # or build it in place, from benchmark/

The second can build from an lcptools checkout you already have:

    uv run python -m src.lcp --source /path/to/lcptools

Then:

    from src import lcp
    lcp.cores("GGGACCTGGTGACC...", level=5)   # [(start, end), ...]
"""

import argparse
import ctypes
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
# The shim's source and build code: benchmark/lcp_shim, the `lcp` extra's package.
_SHIM_PROJECT = _SRC_DIR.parent / "lcp_shim"
_SHIM_PACKAGE = "locale_lcp_shim"
# Where `python -m src.lcp` builds. Overridable so a shared install can keep
# the build outside the checkout.
BUILD_DIR = Path(os.environ.get("LOCALE_LCP_BUILD_DIR", _SRC_DIR / "build" / "lcp"))

_ERRORS = {
    -1: "out of memory",
    -2: "a run of A/C/G/T longer than 2^31 - 1 bp, which lcptools cannot parse",
    -3: "bad argument",
}


class LcpUnavailable(RuntimeError):
    """The LCP shared object has not been built."""


# --------------------------------------------------------------------------- #
# locating and building the shared object
# --------------------------------------------------------------------------- #


def _builder():
    """The shim's build module, from the checkout (not necessarily installed)."""
    path = _SHIM_PROJECT / _SHIM_PACKAGE / "builder.py"
    spec = importlib.util.spec_from_file_location("_lcp_shim_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed_dir() -> Path | None:
    """Directory of the installed `lcp` extra package, if there is one."""
    try:
        return importlib.import_module(_SHIM_PACKAGE).PACKAGE_DIR
    except ImportError:
        return None


def library_path() -> Path | None:
    """The shared object to load: an in-place build wins over the installed one,
    so `python -m src.lcp` can always replace what an install provided."""
    candidates = [BUILD_DIR, _installed_dir()]
    for directory in candidates:
        if directory is not None and (directory / "liblcpshim.so").is_file():
            return directory / "liblcpshim.so"
    return None


def available() -> bool:
    return library_path() is not None


def build(source: str | os.PathLike | None = None, force: bool = False) -> Path:
    """Build the shared object in BUILD_DIR and return its path.

    ``source`` is an lcptools checkout to build from; by default lcptools is
    cloned at the pinned commit. A checkout at any other commit is refused
    unless ``force`` is set, because its cores may differ from the ones
    existing indexes were built with.
    """
    return _builder().build(BUILD_DIR, source, force)


def build_info() -> dict:
    """What the loaded library was made from: lcptools commit and configuration."""
    path = library_path()
    if path is None:
        raise LcpUnavailable(_hint())
    return json.loads((path.parent / "build_info.json").read_text())


def version() -> dict:
    """The lcptools commit and configuration that cores come from: the built
    library's if there is one, otherwise the pinned ones a build would use.

    This is part of an LCP index's identity. Falling back to the pin lets a
    process that never parses anything (a search over a finished index) check
    that identity without the library; an index built from a forced, unpinned
    checkout then mismatches there, which is the right answer.
    """
    if available():
        return build_info()
    builder = _builder()
    return {
        "lcptools_commit": builder.LCPTOOLS_COMMIT,
        "lcptools_config": dict(builder.LCPTOOLS_CONFIG),
    }


# --------------------------------------------------------------------------- #
# use
# --------------------------------------------------------------------------- #

_lib: ctypes.CDLL | None = None


def _hint() -> str:
    return (
        "LCP chunking needs the lcptools shim, which is not installed or built. "
        "Install it with `uv sync --extra lcp`, or build it in place from "
        "benchmark/ with `uv run python -m src.lcp`."
    )


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = library_path()
        if path is None:
            raise LcpUnavailable(_hint())
        lib = ctypes.CDLL(str(path))
        p_i64 = ctypes.POINTER(ctypes.c_int64)
        lib.lcp_shim_cores.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(p_i64),
            ctypes.POINTER(p_i64),
        ]
        lib.lcp_shim_cores.restype = ctypes.c_int64
        lib.lcp_shim_init.argtypes = []
        lib.lcp_shim_init.restype = None
        lib.lcp_shim_init()
        _lib = lib
    return _lib


def cores(seq: str, level: int) -> list[tuple[int, int]]:
    """[start, end) offsets in ``seq`` of its LCP cores at ``level``, by start.

    The sequence is parsed on the forward strand only. It is split at every
    character other than A/C/G/T (either case) and each piece parsed on its
    own, so no core spans one. Consecutive cores overlap; together they cover
    the sequence from the first core's start to the last one's end, which
    leaves some bases at both ends of the sequence in no core. A sequence too
    short for the level has none.
    """
    if level < 1:
        raise ValueError(f"level must be at least 1, got {level}")
    lib = _load()
    # One byte per character, so core offsets index the str directly.
    data = seq.encode("ascii", "replace")
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    starts, ends = p_i64(), p_i64()
    n = lib.lcp_shim_cores(
        data, len(data), level, ctypes.byref(starts), ctypes.byref(ends)
    )
    if n < 0:
        raise RuntimeError(f"lcptools: {_ERRORS.get(n, f'error {n}')}")
    return list(zip(starts[:n], ends[:n]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.lcp",
        description="Build the lcptools shim that LCP chunking loads.",
    )
    parser.add_argument(
        "--source",
        help="lcptools checkout to build from (default: clone the pinned commit)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="build from --source even if it is not at the pinned commit",
    )
    args = parser.parse_args(argv)
    path = build(args.source, args.force)
    info = build_info()
    print(f"built {path}")
    print(f"lcptools {info['lcptools_commit']} {info['lcptools_config']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
