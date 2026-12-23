"""CB and IB DADA file names, headers and weight formats."""

from datetime import datetime

import h5py
import numpy as np

HDR_SIZE = 4096
N_SUBBANDS = 6
SUBBAND_WIDTH = 512
# IB uses raw SNAP signal slots per channel. CB uses the GEMM antenna axis.
N_SIG_SLOTS = 132
N_CB_ANTS = 64
LOCAL_BASENAME = {"cb": "direct.dada", "ib": "direct_ib.dada"}
FORMAT_CB = "int8_snap_weights"
FORMAT_IB = "int8_incoh_bf_weights"
UTC_FMT = "%Y-%m-%d-%H:%M:%S"


def _validate_utc_start(utc_start):
    """Reject anything that isn't a clean %Y-%m-%d-%H:%M:%S string.

    Guards against header injection (e.g. embedded newlines adding rogue DADA
    keys like a second SCALE line) and silent typos in the live header.
    """
    s = str(utc_start)
    try:
        datetime.strptime(s, UTC_FMT)
    except ValueError:
        raise ValueError(
            f"UTC_START {utc_start!r} is not in the required format {UTC_FMT!r} "
            f"(no newlines/extra fields allowed)"
        )
    return s


def build_header(file_size, utc_start, scale, nbit=8):
    """Build a 4096-byte NUL-padded ASCII header."""
    utc_start = _validate_utc_start(utc_start)
    if int(scale) <= 0:
        raise ValueError(f"SCALE must be a positive integer, got {scale!r}")
    lines = [
        f"FILE_SIZE {file_size}",
        f"RESOLUTION {file_size}",
        f"UTC_START {utc_start}",
        f"NBIT {nbit}",
        f"SCALE {scale}",
    ]
    header_str = "\n".join(lines) + "\n"
    header_bytes = header_str.encode("ascii")
    if len(header_bytes) > HDR_SIZE:
        raise ValueError(
            f"Header exceeds {HDR_SIZE} bytes ({len(header_bytes)})"
        )
    return header_bytes.ljust(HDR_SIZE, b"\x00")


def write_dada_file(path, header, data_bytes):
    """Write a DADA-format file (header + data)."""
    with open(path, "wb") as f:
        f.write(header)
        f.write(data_bytes)


def _check_kind(kind):
    if kind not in ("cb", "ib"):
        raise ValueError(f"kind must be 'cb' or 'ib', got {kind!r}")
    return kind


def _check_stream(stream_id):
    if stream_id not in range(N_SUBBANDS):
        raise ValueError(
            f"unknown stream id {stream_id!r} (expected one of "
            f"{list(range(N_SUBBANDS))})"
        )
    return stream_id


def local_staged_name(kind, stream_id):
    """Local staging filename for one kind and stream."""
    _check_kind(kind)
    _check_stream(stream_id)
    return f"{LOCAL_BASENAME[kind]}.{stream_id}"


def _check_format(h5_path, expected_format, kind_label):
    """Open an HDF5 weights file and verify it's the correct kind (CB vs IB).

    REFUSES to proceed if the file's format_type attr says it is the OTHER
    kind. This prevents accidentally posting a CB file to the IB FIFOs (which
    would corrupt the live pipeline since shapes differ) or vice versa.
    """
    with h5py.File(h5_path, "r") as f:
        actual = str(f.attrs.get("format_type", "")).strip()
    if actual and actual != expected_format:
        raise SystemExit(
            f"\nERROR: {h5_path}\n"
            f"  appears to be a {actual!r} file, but you passed it as "
            f"the {kind_label} weights argument (expected "
            f"{expected_format!r}).\n"
            f"  Refusing to upload: this would write the wrong data to "
            f"the {kind_label} FIFOs and could destabilize the live "
            f"pipeline.\n"
            f"  Swap the --weights / --ib-weights args or pass the matching "
            f"file."
        )
    if not actual:
        print(f"  WARNING: {h5_path} has no 'format_type' attribute; "
              f"cannot verify it is a {kind_label} file. Proceeding anyway.")
    return actual


def load_ib_weights(ib_h5_path, expected_n_chan):
    """Load IB weights array and validate its shape against expected_n_chan."""
    _check_format(ib_h5_path, FORMAT_IB, kind_label="IB (incoherent)")
    with h5py.File(ib_h5_path, "r") as f:
        w_ib = f["weights_int8"][:]
        ib_n_chan = f.attrs.get("n_channels", w_ib.shape[0])
        ib_n_inputs = f.attrs.get("n_inputs", w_ib.shape[1])
        ib_scale_meta = f.attrs.get("scale_factor", None)
    if w_ib.shape != (expected_n_chan, N_SIG_SLOTS):
        raise SystemExit(
            f"\nERROR: IB weights shape {w_ib.shape} does not match "
            f"expected ({expected_n_chan}, {N_SIG_SLOTS}). The IB kernel "
            f"expects nsig_per_snap*nsnap = 12*11 = 132 signal slots per "
            f"channel, NOT the CB GEMM antenna count. Rebuild the IB H5 "
            f"with width {N_SIG_SLOTS}."
        )
    if w_ib.dtype != np.uint8:
        raise SystemExit(
            f"\nERROR: IB weights dtype is {w_ib.dtype}, expected uint8."
        )
    print(f"  Shape: {w_ib.shape}  dtype: {w_ib.dtype}")
    print(f"  {int(ib_n_chan)} channels, {int(ib_n_inputs)} SNAP inputs")
    n_nonzero = int((w_ib > 0).sum())
    print(f"  Active entries (nonzero): {n_nonzero:,} / "
          f"{w_ib.size:,}  "
          f"({100.0 * n_nonzero / w_ib.size:.1f}%)")
    if ib_scale_meta is not None:
        print(f"  IB scale_factor metadata: {ib_scale_meta}")
    return w_ib
