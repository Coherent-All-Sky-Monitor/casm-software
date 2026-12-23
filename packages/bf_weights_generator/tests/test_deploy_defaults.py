"""Local DADA files need no site configuration."""

import h5py
import numpy as np
import pytest

from bf_weights_generator import weights_dada


def test_local_staged_names():
    assert weights_dada.local_staged_name("cb", 3) == "direct.dada.3"
    assert weights_dada.local_staged_name("ib", 3) == "direct_ib.dada.3"


def test_staged_file_bytes(tmp_path):
    path = tmp_path / weights_dada.local_staged_name("cb", 0)
    header = weights_dada.build_header(3, "2026-01-01-00:00:00", 32)
    weights_dada.write_dada_file(path, header, b"abc")
    expected = (b"FILE_SIZE 3\nRESOLUTION 3\nUTC_START 2026-01-01-00:00:00\n"
                b"NBIT 8\nSCALE 32\n")
    assert path.read_bytes() == expected.ljust(4096, b"\0") + b"abc"


def test_ib_format_check(tmp_path):
    path = tmp_path / "ib.h5"
    weights = np.ones((2, weights_dada.N_SIG_SLOTS), dtype="u1")
    with h5py.File(path, "w") as f:
        f.attrs["format_type"] = weights_dada.FORMAT_IB
        f["weights_int8"] = weights
    np.testing.assert_array_equal(weights_dada.load_ib_weights(path, 2), weights)
    with pytest.raises(SystemExit, match="expected .*int8_snap_weights"):
        weights_dada._check_format(path, weights_dada.FORMAT_CB, "CB")


def test_recipe_prints_operator_commands(tmp_path, capsys):
    import shlex

    from bf_weights_generator.make_cal_and_weights import RecipeParams, print_operator_commands

    params = RecipeParams(out_dir=str(tmp_path))
    weights = tmp_path / "test weights.h5"
    print_operator_commands(params, weights)
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()
                if line.strip().startswith("casm-deploy-weights ")]
    stage = ["-o", str(tmp_path / "dryrun_run")]
    assert commands == [
        ["casm-deploy-weights", str(weights), *stage],
        ["casm-deploy-weights", str(weights), "--upload", "--save-defaults", *stage],
    ]
