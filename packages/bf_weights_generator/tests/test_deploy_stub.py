"""The old deploy module points users at casm-deploy-weights."""

import subprocess
import sys

from bf_weights_generator import deploy_bf_weights, weights_dada


def test_old_imports_still_work():
    assert deploy_bf_weights.build_header is weights_dada.build_header
    assert deploy_bf_weights.FORMAT_CB == "int8_snap_weights"


def test_running_it_names_the_new_command():
    result = subprocess.run([sys.executable, "-m", "bf_weights_generator.deploy_bf_weights", "--upload"],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "casm-deploy-weights" in result.stderr
