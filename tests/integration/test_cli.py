import subprocess
import sys


def run(args):
    return subprocess.run([sys.executable, "-m", "naura_topopt"] + args,
                          capture_output=True, text=True)


def test_help():
    r = run(["--help"])
    assert r.returncode == 0
    for cmd in ("doctor", "optimize", "train-rl", "report"):
        assert cmd in r.stdout


def test_subcommand_help():
    for cmd in ("doctor", "optimize", "train-rl", "hybrid", "benchmark"):
        r = run([cmd, "--help"])
        assert r.returncode == 0, (cmd, r.stderr)
        assert "usage" in r.stdout.lower()


def test_dry_runs():
    for cmd in ("optimize", "train-rl", "hybrid", "benchmark"):
        r = run([cmd, "--dry-run"])
        assert r.returncode == 0, (cmd, r.stderr, r.stdout)
