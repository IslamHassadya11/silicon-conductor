"""Shared fixtures for the system tests.

The tests treat the stack as a black box: they run the built programs the way a
user would and check what comes out (images, statistics, logs, exit codes).
Set TGD_BUILD_DIR to test a different build, for example a sanitizer build.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("TGD_BUILD_DIR", ROOT / "build"))
GOLDEN = Path(__file__).resolve().parent / "golden"


@pytest.fixture(scope="session")
def binaries():
    """Builds the project once per session if the programs are missing."""
    names = ["tgd_demo", "tgd_tests", "tgd_cmddump"]
    if not all((BUILD / n).exists() for n in names):
        subprocess.run(["cmake", "-S", str(ROOT), "-B", str(BUILD)], check=True)
        subprocess.run(["cmake", "--build", str(BUILD), "-j"], check=True)
    return {n: str(BUILD / n) for n in names}


class Run:
    def __init__(self, proc):
        self.code = proc.returncode
        self.out = proc.stdout
        self.err = proc.stderr

    def stat(self, pattern):
        """Reads one number from the demo's statistics, e.g. stat(r"GPU faults (\\d+)")."""
        m = re.search(pattern, self.out)
        assert m, f"statistic not found: {pattern}"
        return float(m.group(1))


@pytest.fixture
def run():
    def _run(*args, timeout=120):
        proc = subprocess.run(list(args), capture_output=True, text=True, timeout=timeout)
        return Run(proc)
    return _run
