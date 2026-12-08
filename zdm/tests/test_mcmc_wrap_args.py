"""MCMC_wrap.py must accept non-integer values of --zmax and --dmmax."""
import subprocess
import sys
from pathlib import Path

import zdm

SCRIPT = Path(zdm.__file__).resolve().parent / "scripts" / "MCMC" / "MCMC_wrap.py"


def test_float_zmax_and_dmmax_are_accepted():
    # Without -p and -o the script prints a message and exits cleanly, but only after its arguments have been parsed.
    result = subprocess.run([sys.executable, str(SCRIPT), "--zmax", "2.5", "--dmmax", "2500.5"],
                            capture_output=True, text=True, timeout=300)
    assert "invalid int value" not in result.stderr, result.stderr[-500:]
    assert result.returncode == 0, result.stderr[-500:]
    assert "-p and -o flags are required" in result.stdout
