import subprocess
import sys


def test_validate_cli_roundtrip():
    s = "Pt{+2}|L=[ nh3, nh3, cl, cl ]|MAP:{ (1,2), (3,4) }|G:S"
    res = subprocess.run(
        [sys.executable, "-m", "trex.cli", "validate", s],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    out = res.stdout
    assert "MAP:{" in out and "(1,2)" in out and "(3,4)" in out
