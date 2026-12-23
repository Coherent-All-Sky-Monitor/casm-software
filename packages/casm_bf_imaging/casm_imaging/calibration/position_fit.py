"""
X-position fitting for CASM antenna calibration.

Fits antenna x-positions by minimizing phase variance after fringe-stopping.
This implements a grid search approach to find the optimal baseline x-component
that gives the flattest phase across frequency after fringe-stopping.

The approach is based on:
1. For each trial x-position, compute geometric phase toward the Sun
2. Apply fringe-stopping
3. Fit residual delay
4. Measure phase variance (circular variance or std)
5. Best x is the one with minimum variance
"""

import numpy as np
from astropy.time import Time
from dataclasses import dataclass
from typing import Callable

from ..utils.constants import C_LIGHT
from ..utils.coordinates import get_sun_enu, get_sun_altaz, unix_to_astropy_time
from .delay_fit import fit_delay_phase


@dataclass
class PositionFitResult:
    """Result of x-position fitting for a single baseline."""

    # Best-fit x-position
    best_x: float
    # Refined x from parabola fit (if successful)
    best_x_parabola: float
    # Uncertainty estimate from parabola curvature
    sigma_x: float
    # Metric value at best x
    best_score: float
    # Residual delay at best x (seconds)
    best_delay_s: float
    # Phase offset at best x (radians)
    best_phase_offset_rad: float
    # All scores from grid search
    scores: np.ndarray
    # Grid of x values searched
    x_grid: np.ndarray
    # Whether parabola fit was successful
    parabola_fit_success: bool


def metric_circvar(vis: np.ndarray, axis: int = 0) -> float:
    """
    Circular variance metric for phase flatness.

    Circular variance is 1 - |mean(exp(i*phase))|.
    - 0 = perfectly flat phase (all phases aligned)
    - 1 = random phases

    Args:
        vis: Complex visibility array
        axis: Axis along which to compute (default: 0 = frequency)

    Returns:
        Circular variance (0 = flat, 1 = random)
    """
    unit_phasors = np.exp(1j * np.angle(vis))
    r = np.abs(np.mean(unit_phasors, axis=axis))
    return float(np.median(1.0 - r))


def metric_stdev(vis: np.ndarray, axis: int = 0) -> float:
    """
    Phase standard deviation metric.

    Args:
        vis: Complex visibility array
        axis: Axis along which to compute (default: 0 = frequency)

    Returns:
        Median of phase standard deviation across the other axis
    """
    phases = np.angle(vis)
    return float(np.median(np.std(phases, axis=axis)))


def geometric_phase_for_baseline(
    freq_hz: np.ndarray,
    times: Time,
    baseline_enu: np.ndarray,
    source_enu_func: Callable = None,
) -> np.ndarray:
    """
    Compute geometric phase for a baseline toward a source.

    Args:
        freq_hz: Frequency array in Hz, shape (n_freq,)
        times: Astropy Time array, shape (n_times,)
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function returning (sE, sN, sU) for times.
                        Default: get_sun_enu

    Returns:
        Geometric phase array, shape (n_freq, n_times)
    """
    if source_enu_func is None:
        source_enu_func = get_sun_enu

    sE, sN, sU = source_enu_func(times)
    bE, bN, bU = baseline_enu

    # Geometric delay: τ = (b · s) / c
    tau = (bE * sE + bN * sN + bU * sU) / C_LIGHT

    # Phase = 2π × f × τ
    phase = 2 * np.pi * freq_hz[:, None] * tau[None, :]
    return phase


def fit_parabola_uncertainty(
    x_grid: np.ndarray,
    scores: np.ndarray,
    n_points: int = 5,
) -> tuple[float, float, bool]:
    """
    Fit parabola near minimum to refine position and estimate uncertainty.

    Args:
        x_grid: Grid of x-values
        scores: Corresponding score values
        n_points: Number of points around minimum to use for fit

    Returns:
        Tuple of (refined_x, sigma_x, success)
        - refined_x: Parabola vertex x-position
        - sigma_x: Uncertainty estimate from curvature
        - success: Whether fit was successful
    """
    # Find minimum index
    min_idx = np.argmin(scores)

    # Get region around minimum
    half_n = n_points // 2
    start = max(0, min_idx - half_n)
    end = min(len(x_grid), min_idx + half_n + 1)

    if end - start < 3:
        # Not enough points for parabola fit
        return x_grid[min_idx], np.nan, False

    x_region = x_grid[start:end]
    y_region = scores[start:end]

    # Fit parabola: y = a*x^2 + b*x + c
    try:
        coeffs = np.polyfit(x_region, y_region, 2)
        a, b, c = coeffs

        if a <= 0:
            # Parabola opens downward - not valid
            return x_grid[min_idx], np.nan, False

        # Vertex: x = -b / (2a)
        x_vertex = -b / (2 * a)

        # Uncertainty: σ ≈ √(1/a) (from curvature)
        sigma = np.sqrt(1.0 / a) if a > 0 else np.nan

        # Check if vertex is within reasonable range
        if x_vertex < x_grid[0] - 0.5 or x_vertex > x_grid[-1] + 0.5:
            return x_grid[min_idx], sigma, False

        return x_vertex, sigma, True

    except Exception:
        return x_grid[min_idx], np.nan, False


def auto_select_time_window(
    vis: np.ndarray,
    times: Time | np.ndarray,
    freq_mask: np.ndarray,
    sun_alt_min_deg: float = 10.0,
    amp_quantile: float = 0.75,
    min_block_minutes: float = 3.0,
) -> tuple[np.ndarray, dict]:
    """
    Automatically select time window based on Sun altitude and signal amplitude.

    Args:
        vis: Visibility array, shape (n_times, n_freq)
        times: Time array (Astropy Time or Unix timestamps)
        freq_mask: Boolean mask for good frequencies
        sun_alt_min_deg: Minimum Sun altitude in degrees
        amp_quantile: Amplitude quantile threshold (relative to sun-up times)
        min_block_minutes: Minimum contiguous block length in minutes

    Returns:
        Tuple of (time_mask, metadata)
        - time_mask: Boolean array marking selected times
        - metadata: Dict with diagnostic info (sun_alt, amplitude, etc.)
    """
    if not isinstance(times, Time):
        times = unix_to_astropy_time(times)

    # Get Sun altitude
    alt_deg, _ = get_sun_altaz(times)
    sun_up = alt_deg >= sun_alt_min_deg

    if not np.any(sun_up):
        raise ValueError(f"No times satisfy Sun altitude >= {sun_alt_min_deg} deg")

    # Compute band-averaged amplitude
    amp_t = np.mean(np.abs(vis[:, freq_mask]), axis=1)

    # Threshold based on quantile of sun-up amplitudes
    thr = np.quantile(amp_t[sun_up], amp_quantile)
    good = sun_up & (amp_t >= thr)

    # Find largest contiguous block
    blk = _largest_true_block(good)
    if blk is None:
        raise ValueError("No contiguous block found after Sun-up + amplitude threshold")

    a, b = blk

    # Check minimum length
    dt_med = np.median(np.diff(times.unix))
    min_len = int(np.ceil((min_block_minutes * 60.0) / dt_med))
    if (b - a) < min_len:
        raise ValueError(
            f"Best block too short: {(b-a)*dt_med/60:.1f} min < {min_block_minutes} min"
        )

    # Create time mask
    time_mask = np.zeros(len(times), dtype=bool)
    time_mask[a:b] = True

    metadata = {
        "sun_alt_deg": alt_deg,
        "amplitude": amp_t,
        "sun_up_mask": sun_up,
        "threshold_amp": thr,
        "block_indices": (a, b),
        "block_length_min": (b - a) * dt_med / 60.0,
        "dt_median_s": dt_med,
    }

    return time_mask, metadata


def _largest_true_block(mask: np.ndarray) -> tuple[int, int] | None:
    """Find the largest contiguous block of True values in a boolean array."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None

    splits = np.where(np.diff(idx) != 1)[0] + 1
    runs = np.split(idx, splits)
    run = max(runs, key=len)
    return int(run[0]), int(run[-1] + 1)


def fit_x_position(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func: Callable = None,
    freq_mask: np.ndarray = None,
    time_mask: np.ndarray = None,
    fringe_stop_sign: int = -1,
    x_scan_min: float = -4.0,
    x_scan_max: float = +4.0,
    x_scan_step: float = 0.05,
    metric: str = "circvar",
) -> PositionFitResult:
    """
    Fit x-position by grid search to minimize phase variance.

    Args:
        vis: Visibility array, shape (n_times, n_freq) for single baseline
        freq_hz: Frequency array in Hz
        times: Astropy Time or Unix timestamps
        baseline_enu: Initial baseline vector [E, N, U] in meters.
                     Only the E (x) component will be varied.
        source_enu_func: Function returning (sE, sN, sU) for times.
                        Default: get_sun_enu (Sun direction)
        freq_mask: Boolean mask for good frequencies (default: all True)
        time_mask: Boolean mask for times to use (default: all True)
        fringe_stop_sign: Sign for fringe-stop correction (-1 or +1). Default: -1
        x_scan_min: Minimum x-position to scan (meters)
        x_scan_max: Maximum x-position to scan (meters)
        x_scan_step: Step size for x-scan (meters)
        metric: Metric to minimize - "circvar" (default) or "stdev"

    Returns:
        PositionFitResult with best-fit x, uncertainty, and diagnostic data
    """
    if not isinstance(times, Time):
        times = unix_to_astropy_time(times)

    n_times, n_freq = vis.shape

    if freq_mask is None:
        freq_mask = np.ones(n_freq, dtype=bool)
    if time_mask is None:
        time_mask = np.ones(n_times, dtype=bool)

    # Choose metric function
    if metric.lower() == "circvar":
        metric_func = metric_circvar
    elif metric.lower() == "stdev":
        metric_func = metric_stdev
    else:
        raise ValueError(f"Unknown metric: {metric}. Use 'circvar' or 'stdev'.")

    # Build x-grid
    x_grid = np.arange(x_scan_min, x_scan_max + 0.5 * x_scan_step, x_scan_step)
    scores = np.zeros(len(x_grid), dtype=float)

    # Fixed y, z from baseline
    y_fixed = baseline_enu[1]
    z_fixed = baseline_enu[2]

    # Select good data
    vis_sel = vis[time_mask][:, freq_mask]  # (n_times_sel, n_freq_sel)
    freq_hz_sel = freq_hz[freq_mask]
    times_sel = times[time_mask]

    best_idx = 0
    best_score = np.inf
    best_delay_s = 0.0
    best_phase_offset_rad = 0.0

    for i, x in enumerate(x_grid):
        # Trial baseline
        b_trial = np.array([x, y_fixed, z_fixed], dtype=float)

        # Geometric phase
        phi_geom = geometric_phase_for_baseline(
            freq_hz_sel, times_sel, b_trial, source_enu_func
        )

        # Apply fringe-stop: V_fs = V × exp(sign × 1j × φ)
        phasor = np.exp(fringe_stop_sign * 1j * phi_geom)
        vis_fs = vis_sel * phasor.T  # Shape: (n_times_sel, n_freq_sel)

        # Time-average for delay fitting
        vis_fs_avg = np.nanmean(vis_fs, axis=0)

        # Fit delay
        delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz_sel)

        # Apply delay correction
        phase_correction = 2 * np.pi * freq_hz_sel * delay_s + phase_offset_rad
        vis_cal = vis_fs * np.exp(-1j * phase_correction)[None, :]

        # Compute metric on calibrated data
        # We want to evaluate over time, so transpose: (n_freq_sel, n_times_sel)
        vis_cal_ft = vis_cal.T
        score = metric_func(vis_cal_ft, axis=0)  # Metric over frequency
        scores[i] = score

        if score < best_score:
            best_score = score
            best_idx = i
            best_delay_s = delay_s
            best_phase_offset_rad = phase_offset_rad

    # Parabola refinement
    best_x_parabola, sigma_x, parabola_success = fit_parabola_uncertainty(
        x_grid, scores
    )

    return PositionFitResult(
        best_x=x_grid[best_idx],
        best_x_parabola=best_x_parabola if parabola_success else x_grid[best_idx],
        sigma_x=sigma_x,
        best_score=best_score,
        best_delay_s=best_delay_s,
        best_phase_offset_rad=best_phase_offset_rad,
        scores=scores,
        x_grid=x_grid,
        parabola_fit_success=parabola_success,
    )


def fit_x_positions_all_baselines(
    vis_all: np.ndarray,
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baselines: list[dict],
    source_enu_func: Callable = None,
    freq_mask: np.ndarray = None,
    time_mask: np.ndarray = None,
    fringe_stop_sign: int = -1,
    x_scan_min: float = -4.0,
    x_scan_max: float = +4.0,
    x_scan_step: float = 0.05,
    x_scan_overrides: dict = None,
    metric: str = "circvar",
    verbose: bool = True,
) -> dict[int, PositionFitResult]:
    """
    Fit x-positions for all baselines.

    Args:
        vis_all: Visibility array, shape (n_times, n_freq, n_baselines)
        freq_hz: Frequency array in Hz
        times: Astropy Time or Unix timestamps
        baselines: List of baseline dicts from layout.get_baselines()
        source_enu_func: Function returning (sE, sN, sU) for times
        freq_mask: Boolean mask for good frequencies
        time_mask: Boolean mask for times to use
        fringe_stop_sign: Sign for fringe-stop correction (-1 or +1)
        x_scan_min: Default minimum x-position to scan (meters)
        x_scan_max: Default maximum x-position to scan (meters)
        x_scan_step: Default step size for x-scan (meters)
        x_scan_overrides: Dict mapping feng_idx to override params:
                         {feng_idx: {'x_min': float, 'x_max': float, 'x_step': float}}
        metric: Metric to minimize - "circvar" or "stdev"
        verbose: Print progress

    Returns:
        Dict mapping target_feng_idx to PositionFitResult
    """
    if x_scan_overrides is None:
        x_scan_overrides = {}

    results = {}

    for i, baseline in enumerate(baselines):
        target_feng_idx = baseline["target_feng_idx"]
        baseline_enu = baseline["baseline_enu"]
        label = baseline["label"]

        # Get scan parameters (with possible override)
        override = x_scan_overrides.get(target_feng_idx, {})
        x_min = override.get("x_min", x_scan_min)
        x_max = override.get("x_max", x_scan_max)
        x_step = override.get("x_step", x_scan_step)

        if verbose:
            print(f"[{i+1}/{len(baselines)}] Fitting {label} (x: {x_min:.1f} to {x_max:.1f} m)")

        # Extract this baseline's visibility
        vis = vis_all[:, :, i]

        # Fit x-position
        result = fit_x_position(
            vis=vis,
            freq_hz=freq_hz,
            times=times,
            baseline_enu=baseline_enu,
            source_enu_func=source_enu_func,
            freq_mask=freq_mask,
            time_mask=time_mask,
            fringe_stop_sign=fringe_stop_sign,
            x_scan_min=x_min,
            x_scan_max=x_max,
            x_scan_step=x_step,
            metric=metric,
        )

        results[target_feng_idx] = result

        if verbose:
            x_best = result.best_x_parabola if result.parabola_fit_success else result.best_x
            print(f"    Best x: {x_best:.3f} m (σ={result.sigma_x:.3f} m), "
                  f"score: {result.best_score:.4f}, delay: {result.best_delay_s*1e9:.2f} ns")

    return results
