"""Compile lcp_shim.c together with the lcptools sources into one shared object.

Standard library only: this runs inside the package build (setup.py) as well
as from the benchmark (`python -m src.lcp`).
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

LCPTOOLS_URL = "https://github.com/BilkentCompGen/lcptools.git"
# v2.1. The cores an index is built from depend on the lcptools version, so the
# build is pinned to one commit.
LCPTOOLS_COMMIT = "9dcc05f6eb7dc2fb560aec5d122e4d4ee8074ec4"
# lcptools' compile-time configuration (its `make install LABEL= POS= DCT=`).
LCPTOOLS_CONFIG = {"LABEL": 32, "POS": 32, "DCT": 1}

SHIM_SOURCE = Path(__file__).resolve().parent / "lcp_shim.c"
LIBRARY_NAME = "liblcpshim.so"
BUILD_INFO_NAME = "build_info.json"

_LCPTOOLS_SOURCES = ("encoding.c", "core.c", "lps.c")


def _run(cmd: list[str], **kwargs) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def _compiler() -> str:
    # gcc before cc: on Cray systems `cc` is the compiler wrapper, which links
    # MPI and friends into everything it builds.
    for name in (os.environ.get("CC"), "gcc", "cc", "clang"):
        if name and shutil.which(name):
            return name
    raise RuntimeError("no C compiler found (tried $CC, gcc, cc, clang)")


def _fetch(dest: Path) -> None:
    """Shallow-fetch lcptools at the pinned commit into ``dest``."""
    if not shutil.which("git"):
        raise RuntimeError(
            "git is needed to download lcptools; install it, or point "
            "LCPTOOLS_SOURCE at an lcptools checkout"
        )
    dest.mkdir(parents=True)
    _run(["git", "init", "-q"], cwd=dest)
    _run(["git", "remote", "add", "origin", LCPTOOLS_URL], cwd=dest)
    _run(["git", "fetch", "-q", "--depth", "1", "origin", LCPTOOLS_COMMIT], cwd=dest)
    _run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest)


def _source_commit(source: Path) -> str | None:
    try:
        return _run(["git", "-C", str(source), "rev-parse", "HEAD"])
    except (RuntimeError, FileNotFoundError):
        return None


def build(
    out_dir: str | os.PathLike,
    source: str | os.PathLike | None = None,
    force: bool = False,
) -> Path:
    """Build LIBRARY_NAME (and BUILD_INFO_NAME beside it) in ``out_dir``.

    ``source`` is an lcptools checkout to build from; by default lcptools is
    cloned at LCPTOOLS_COMMIT. A checkout at any other commit is refused
    unless ``force`` is set, because its cores may differ from the ones
    existing indexes were built with.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp = Path(tmp)
        if source is None:
            src = tmp / "lcptools"
            _fetch(src)
            commit = LCPTOOLS_COMMIT
        else:
            src = Path(source).resolve()
            commit = _source_commit(src)
            if commit != LCPTOOLS_COMMIT and not force:
                raise RuntimeError(
                    f"{src} is at commit {commit}, not the pinned {LCPTOOLS_COMMIT}; "
                    "force the build to use it anyway"
                )
        missing = [
            f for f in (*_LCPTOOLS_SOURCES, "config.h.in") if not (src / f).is_file()
        ]
        if missing:
            raise RuntimeError(f"{src} is not an lcptools source tree: no {missing}")

        # lcptools' Makefile generates config.h the same way.
        config = (src / "config.h.in").read_text()
        for key, value in LCPTOOLS_CONFIG.items():
            config = config.replace(f"@{key}@", str(value))
        include = tmp / "include"
        include.mkdir()
        (include / "config.h").write_text(config)

        lib = tmp / LIBRARY_NAME
        _run(
            [
                _compiler(), "-O3", "-fPIC", "-shared", "-std=gnu99",
                f"-I{include}", f"-I{src}",
                *(str(src / f) for f in _LCPTOOLS_SOURCES), str(SHIM_SOURCE),
                "-lm", "-o", str(lib),
            ]
        )  # fmt: skip
        info = {"lcptools_commit": commit, "lcptools_config": LCPTOOLS_CONFIG}
        (tmp / BUILD_INFO_NAME).write_text(json.dumps(info, indent=1, sort_keys=True))
        # Rename into place last, so a failed build never leaves a half-written
        # library behind and a concurrent reader sees the old one or the new one.
        os.replace(tmp / BUILD_INFO_NAME, out_dir / BUILD_INFO_NAME)
        os.replace(lib, out_dir / LIBRARY_NAME)
    return out_dir / LIBRARY_NAME
