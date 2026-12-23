"""
Visibility file reading and NPZ output.

This module handles reading raw .dat visibility files and writing
processed data to NPZ format.
"""

import gc
import glob
import os
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from . import baselines
from .formats import VisibilityFormat


def extract_file_index(path: str) -> int:
    """
    Extract numeric index from file path (e.g., "file.123" -> 123).

    Args:
        path: File path

    Returns:
        Integer index, or -1 if no index found
    """
    m = re.search(r"\.(\d+)$", path)
    return int(m.group(1)) if m else -1


def discover_files(base_path: str, base_str: str) -> dict[int, str]:
    """
    Find all .{index} files for an observation.

    Args:
        base_path: Directory containing visibility files
        base_str: Observation identifier (UTC timestamp like "2026-01-27-20:38:33")

    Returns:
        Dict mapping file index to full path
    """
    pattern = os.path.join(base_path, f"{base_str}.*")
    files = glob.glob(pattern)
    idx_to_path = {}
    for f in files:
        idx = extract_file_index(f)
        if idx >= 0:
            idx_to_path[idx] = f
    return idx_to_path


def fmt_datetime(ts_unix: float, tz: str = "UTC") -> str:
    """Format Unix timestamp as human-readable string."""
    tz_obj = ZoneInfo(tz) if tz != "UTC" else timezone.utc
    return datetime.fromtimestamp(ts_unix, tz=tz_obj).strftime("%Y-%m-%d %H:%M:%S %Z")


def read_visibilities(
    base_path: str,
    base_str: str,
    fmt: VisibilityFormat,
    time_start: str | datetime | None = None,
    time_end: str | datetime | None = None,
    time_tz: str = "UTC",
    ref: int | None = None,
    targets: list[int] | None = None,
    verbose: bool = True,
) -> dict:
    """
    Read visibility data from .dat files.

    Args:
        base_path: Directory containing visibility files
        base_str: Observation identifier (UTC timestamp)
        fmt: VisibilityFormat (PRE_JAN27 or POST_JAN27)
        time_start: Start time (None = from beginning)
        time_end: End time (None = to end)
        time_tz: Timezone for time_start/end interpretation
        ref: Reference input index for baseline extraction (None = return all baselines)
        targets: Target input indices (None with ref = all other inputs as targets)
        verbose: Print progress messages

    Returns:
        dict with keys:
            - vis: Visibility array (T, F, nbaseline) complex64 or (T, F, ntarget) if ref specified
            - freq_mhz: Frequency axis in MHz (ascending)
            - freq_hz: Frequency axis in Hz (ascending)
            - time_unix: Unix timestamps for each integration
            - metadata: Dict with format info, baseline info, etc.

    Raises:
        RuntimeError: If required files are missing
        ValueError: If time range is invalid
    """
    tz_obj = ZoneInfo(time_tz) if time_tz != "UTC" else timezone.utc

    # Parse time inputs
    def parse_dt(spec):
        if spec is None:
            return None
        if isinstance(spec, str):
            dt = datetime.fromisoformat(spec)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=tz_obj)
            return dt
        return spec.replace(tzinfo=tz_obj) if spec.tzinfo is None else spec

    utc_start_dt = parse_dt(time_start)
    utc_end_dt = parse_dt(time_end)
    if utc_start_dt:
        utc_start_dt = utc_start_dt.astimezone(timezone.utc)
    if utc_end_dt:
        utc_end_dt = utc_end_dt.astimezone(timezone.utc)

    # Discover files
    idx_to_path = discover_files(base_path, base_str)
    if not idx_to_path:
        raise RuntimeError(f"No files found for {base_str} in {base_path}")
    if 0 not in idx_to_path:
        raise RuntimeError("Missing required first file (suffix .0)")

    available_idxs = sorted(idx_to_path.keys())
    max_idx = available_idxs[-1]

    # Parse base time
    t0_unix = datetime.strptime(base_str, "%Y-%m-%d-%H:%M:%S").replace(
        tzinfo=timezone.utc
    ).timestamp()

    file_dur_s = fmt.file_duration_s
    data_start_unix = t0_unix
    data_end_unix = t0_unix + (max_idx + 1) * file_dur_s

    if verbose:
        print(f"Data span: {fmt_datetime(data_start_unix)} -> {fmt_datetime(data_end_unix)}")
        print(f"Files available: {len(available_idxs)} (indices 0-{max_idx})")

    # Determine time range
    utc_start_unix = utc_start_dt.timestamp() if utc_start_dt else data_start_unix
    utc_end_unix = utc_end_dt.timestamp() if utc_end_dt else data_end_unix

    if utc_start_unix < data_start_unix or utc_end_unix > data_end_unix:
        raise ValueError(
            f"Requested time range outside available data.\n"
            f"Requested: {fmt_datetime(utc_start_unix)} -> {fmt_datetime(utc_end_unix)}\n"
            f"Available: {fmt_datetime(data_start_unix)} -> {fmt_datetime(data_end_unix)}"
        )

    # Convert to integration indices
    def ceil_div(a, b):
        return int(np.ceil(a / b))

    delta_start = utc_start_unix - t0_unix
    delta_end = utc_end_unix - t0_unix

    k_start = ceil_div(delta_start, fmt.dt_raw_s)
    k_stop = ceil_div(delta_end, fmt.dt_raw_s)
    if k_stop <= k_start:
        raise ValueError("Requested window contains zero integrations")

    file_start_idx = k_start // fmt.ntime_per_file
    file_stop_idx_excl = (k_stop - 1) // fmt.ntime_per_file + 1
    needed_file_idxs = list(range(file_start_idx, file_stop_idx_excl))

    missing = [i for i in needed_file_idxs if i not in idx_to_path]
    if missing:
        raise RuntimeError(f"Missing required .dat files for indices: {missing}")

    if verbose:
        print(f"Reading integrations {k_start}-{k_stop} from files {needed_file_idxs[0]}-{needed_file_idxs[-1]}")

    # Build frequency axis (ascending)
    freq_mhz = (
        fmt.freq_end_voltage_mhz - fmt.chan_bw_mhz * np.arange(fmt.nchan, dtype=np.float64)
    )[::-1].astype(np.float32)
    freq_hz = freq_mhz * 1e6

    # Baseline extraction setup
    nbaseline = fmt.n_baselines
    bl_idx = None
    bl_conj = None
    extract_specific = ref is not None

    if extract_specific:
        if targets is None:
            targets = [i for i in range(fmt.nsig) if i != ref]
        bl_idx, bl_conj = baselines.build_baseline_plan(ref, targets, fmt.nsig)
        n_output = len(targets)
    else:
        n_output = nbaseline

    # Read files
    vis_chunks = []
    time_chunks = []
    kept_files = []

    denom = fmt.nchan * nbaseline * 2  # int32 count per integration

    for file_idx in needed_file_idxs:
        fpath = idx_to_path[file_idx]

        # Global integrations in this file
        k0 = file_idx * fmt.ntime_per_file
        k1 = (file_idx + 1) * fmt.ntime_per_file

        s0 = max(k_start, k0) - k0
        s1 = min(k_stop, k1) - k0
        if s1 <= s0:
            continue

        if verbose:
            print(f"  Reading file .{file_idx} integrations [{s0}:{s1}]")

        raw = np.fromfile(fpath, dtype=np.int32)
        if raw.size % denom != 0:
            raise ValueError(
                f"File {fpath} has {raw.size} int32s, not divisible by {denom}"
            )

        ntime = raw.size // denom
        if ntime != fmt.ntime_per_file:
            raise ValueError(
                f"{os.path.basename(fpath)} has ntime={ntime}, expected {fmt.ntime_per_file}"
            )

        # Reshape to (ntime, nchan, nbaseline, 2)
        xcorrs = raw.reshape(ntime, fmt.nchan, nbaseline, 2)
        del raw

        # Slice selected integrations
        xcorrs = xcorrs[s0:s1, :, :, :]

        if extract_specific:
            # Extract specific baselines
            xsel = xcorrs[:, :, bl_idx, :]
            del xcorrs
            v = (xsel[..., 0].astype(np.float32) + 1j * xsel[..., 1].astype(np.float32))
            del xsel
            # Apply conjugation
            if np.any(bl_conj):
                v[:, :, bl_conj] = np.conj(v[:, :, bl_conj])
        else:
            # Return all baselines as complex
            v = (xcorrs[..., 0].astype(np.float32) + 1j * xcorrs[..., 1].astype(np.float32))
            del xcorrs

        # Reverse frequency axis to ascending
        v = v[:, ::-1, :]

        # Build times for these integrations
        t_file_start = t0_unix + file_idx * file_dur_s
        t_local = t_file_start + fmt.dt_raw_s * np.arange(fmt.ntime_per_file, dtype=np.float64)
        t_sel = t_local[s0:s1]

        vis_chunks.append(v.astype(np.complex64))
        time_chunks.append(t_sel)
        kept_files.append(os.path.basename(fpath))

        gc.collect()

    if not vis_chunks:
        raise RuntimeError("No data collected after slicing")

    vis = np.concatenate(vis_chunks, axis=0)
    time_unix = np.concatenate(time_chunks)

    del vis_chunks, time_chunks
    gc.collect()

    if verbose:
        print(f"Output shape: {vis.shape} ({vis.dtype})")
        print(f"Frequency: {freq_mhz[0]:.3f} -> {freq_mhz[-1]:.3f} MHz (ascending)")
        print(f"Time samples: {len(time_unix)}")

    metadata = dict(
        format_name=fmt.name,
        nsig=fmt.nsig,
        dt_raw_s=fmt.dt_raw_s,
        ntime_per_file=fmt.ntime_per_file,
        nchan=fmt.nchan,
        chan_bw_mhz=fmt.chan_bw_mhz,
        freq_end_voltage_mhz=fmt.freq_end_voltage_mhz,
        base_str=base_str,
        base_path=base_path,
        files=kept_files,
        freq_order="ascending",
    )

    if extract_specific:
        metadata["ref"] = ref
        metadata["targets"] = targets
        metadata["baseline_convention"] = "V(ref,target) with conjugation when ref>target"

    return dict(
        vis=vis,
        freq_mhz=freq_mhz,
        freq_hz=freq_hz,
        time_unix=time_unix,
        metadata=metadata,
    )
