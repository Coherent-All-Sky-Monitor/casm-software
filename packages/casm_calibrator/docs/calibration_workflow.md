# SVD calibration workflow

**Date**: 2026-03-11
**Package**: `casm_calibrator`
**Band**: 375-468.75 MHz, 3072 channels, channel BW = 0.030517578125 MHz

---

## Overview

```
Raw .dat files
    │
    Step 1, Visibility Loading (visibility.py)
Flat baselines to NxN Hermitian matrix  (T, F, N, N)
    │
    Step 2, Fringe Stopping (fringe_stop.py)
Remove geometric phase toward source  (T, F, N, N)
    │
    Step 3, Transit Window + Time Average
Time mask to mean over T  (F, N, N)
    │
    Step 4, SVD Calibration (svd.py)
Per-channel / per-block SVD to gains (N, F)
    │
    Step 5, Output NPZ (output.py)
weights, gains, flags, freqs_hz, ant_ids for bf_weights_generator
```

---

## Step 1. Visibility Loading (`visibility.py`)

The CASM correlator outputs all baselines as a flat upper-triangular array.
Baseline order follows the **visibility index** (`AntennaMapping.vis_index`,
not antenna ID):

```
vis_index(i), vis_index(j)  with  vis_index(i) <= vis_index(j)
```

On the rebuilt array (from observation `2026-12-19-06:22:24`) the visibility
index equals the raw SNAP input `packet_index` up to 63 and is
`packet_index - 2` above 65; on older layouts the two are equal. A dual-pol
layout is solved one pol at a time: pass `AntennaMapping.load(csv, pol=p)`.

The flat index is computed via `casm_io.correlator.baselines.triu_flat_index(nsig, ii, jj)`.

### Hermitian assembly

For each antenna pair (i, j) in the active set:

```
pi = vis_index(ant_i)
pj = vis_index(ant_j)

ii = min(pi, pj),  jj = max(pi, pj)

flat_index(i,j) = triu_flat_index(nsig, ii, jj)

if pi > pj:
    # baseline stored as (j→i), so V[i,j] = conj(stored)
    bl_conj[i,j] = True

V_matrix[t, f, i, j] = V_flat[t, f, flat_index] [conjugated if bl_conj]
V_matrix[t, f, j, i] = conj(V_matrix[t, f, i, j])   # Hermitian symmetry
```

**Shape**: `(T, F, N, N)` complex64.
**Frequency order**: always reversed to **ascending** (375 to 468.75 MHz) during load.

---

## Step 2. Fringe Stopping (`fringe_stop.py`)

Removes the rapidly rotating geometric phase from each baseline, phasing
all integrations toward a named source.

### Antenna positions

```
r_a  = ENU position of antenna a  [shape (N, 3), meters]
```

Loaded from antenna CSV via `casm_io.correlator.mapping.AntennaMapping`.

### Source direction

```
s_enu(t)  = ENU unit vector toward source at each timestamp t  [shape (T, 3)]
```

Computed by `casm_vis_analysis.sources.source_enu(source_name, time_unix)`.

### Per-antenna geometric delay

```
tau_a(t) = dot(s_enu(t), r_a) / c_light       [seconds, shape (T, N)]
```

### Per-antenna phase

```
phi_a(t, f) = -2*pi * f * tau_a(t)            [radians, shape (T, F, N)]
```

Sign convention: **negative** (matches `casm_vis_analysis.fringe_stop` with `sign=-1`).

### Differential application to visibilities

```
V_fs[t, f, i, j] = V[t, f, i, j] * exp(1j * (phi_j - phi_i))
                 = V[t, f, i, j] * exp(-1j * 2*pi * f * (tau_j - tau_i))
```

This is mathematically equivalent to the per-baseline formula:

```
tau_{ij}(t) = dot(s_enu(t), r_j - r_i) / c    [baseline delay]
V_fs[t, f, i, j] = V[t, f, i, j] * exp(-1j * 2*pi * f * tau_{ij}(t))
```

The old `correlator_analysis` code used the explicit per-baseline loop form;
`casm_calibrator` uses the vectorized per-antenna form, with the same geometric phase.

---

## Step 3. Transit Window & Time Averaging

The transit window is determined by `casm_vis_analysis.sources.find_transit_window()`,
which finds the contiguous block of integrations where the source is above horizon
near culmination. The old code used hard-coded PST time strings (e.g. `"8:00"–"14:00"`).

```
# Restrict to transit window
V_transit[t, f, i, j] = V_fs[t in transit, f, i, j]   shape (T', F, N, N)

# Time average
V_avg[f, i, j] = mean_t(V_transit[t, f, i, j])          shape (F, N, N)
```

Number of integrations averaged = `n_time_averaged` (e.g. 137 for Feb19).

---

## Step 4. SVD Calibration (`svd.py`)

### Matrix preparation

Three modes (selected via `--svd-mode`):

| Mode | Input matrix |
|------|-------------|
| `phase-only` | `M[i,j] = exp(1j * angle(V_avg[i,j]))`, unit amplitude |
| `cross-only` | `M = V_avg` with diagonal zeroed (no autocorrelations) |
| `raw` | `M = V_avg`, autocorrelation power dominates, worst |

**Recommended**: `phase-only` (best handles large auto-power variation, 30×).

### Per-channel SVD

For each frequency channel `f`:

```
M = prepare(V_avg[f])       # shape (N, N)

U, Σ, Vh = SVD(M)           # M = U Σ Vh

rank1_ratio[f] = Σ[0] / Σ[1]

if rank1_ratio[f] >= threshold:
    flags[f] = True          # good channel

    g_a = exp(1j * angle(U[a, 0]))    # phase of dominant left singular vector
    g *= exp(-1j * angle(g[ref_ant])) # zero reference antenna phase

    gains[:, f] = g
    weights[:, f] = conj(g)
```

For a rank-1 matrix `M ≈ g g^H`, the leading left singular vector
`U[:, 0]` is proportional to the antenna gain vector `g`.

### SVD convention note

`numpy.linalg.svd(M)` returns `U, Σ, Vh` such that `M = U @ diag(Σ) @ Vh`.
- `U[:, 0]` = first **left** singular vector (columns of U), shape `(N,)` per antenna
- `Vh[0, :]` = first **right** singular vector (rows of Vh), shape `(N,)` per antenna

For a Hermitian positive-semidefinite M: `U[:, 0] = conj(Vh[0, :])`.
Phase-only mode computes `g = exp(1j * angle(U[:, 0]))`.

### Block SVD (optional)

When `--block-size B > 1`, average `B` adjacent channels before SVD to boost SNR:

```
V_block[b] = mean(V_avg[b*B : (b+1)*B], axis=0)    shape (N, N)
```

Failed blocks (rank1_ratio < threshold) are filled by linear interpolation
of unwrapped phase from good neighbors, then wrapped back to unit-amplitude phasors.
Block gains are then replicated to all per-channel slots.

### Threshold

| Workflow | Default threshold | Feb19 pass rate |
|----------|------------------|-----------------|
| Old (`correlator_analysis`) | **2.0** | 62% |
| New (`casm_calibrator`) | **4.0** | lower |

**Use `--threshold 2.0` for apples-to-apples comparison with old Feb19 results.**

---

## Step 5. Output NPZ (`output.py`)

```
weights:    (N, F) complex64   = conj(gains)
gains:      (N, F) complex64   = exp(1j * angle(U[:,0]))
flags:      (F,)   bool        = True for channels that pass SVD and RFI screening
freqs_hz:   (F,)   float64     ascending
freqs_mhz:  (F,)   float64     ascending
ant_ids:    (N,)   int         1-indexed
ref_ant_id: int
source:     str
```

Flagged channels: `weights[:, ~flags] = 0`.

---

## Step 6. Beamforming (`bf_weights_generator`)

```
# Geometric delay for a given beam direction (l, m, n):
tau_geo(beam, ant) = -(x*l + y*m + z*n) / c

# Geometric weight:
w_geo(f, ant, beam) = exp(-2*pi*i * f * tau_geo(beam, ant))

# Total weight (calibration × geometry):
w_total(f, ant, beam) = w_cal(f, ant) * w_geo(f, ant, beam)
                      = conj(gain(f, ant)) * exp(-2*pi*i * f * tau_geo)
```

For this 512-beam example, the int8 weights have shape
`(2, 3072, 2, 512, 64)` in real/imaginary, channel, polarization, beam and
antenna-slot order.

---

## Old vs New Comparison

### Key differences

| Parameter | Old (`correlator_analysis`) | New (`casm_calibrator`) |
|-----------|----------------------------|------------------------|
| SVD threshold default | **2.0** | **4.0** |
| Transit window | Hard-coded PST strings | `find_transit_window()` auto |
| Fringe stop | Per-baseline loop | Per-antenna vectorized (same math) |
| Phase sign | `-2π f τ` | `-2π f τ` (same) |
| Gain extraction | `exp(1j*angle(U[:,0]))` | `exp(1j*angle(U[:,0]))` (same) |
| Ref ant zeroing | Yes (ant_id=5) | Yes (`--ref-ant 5`) |
| `freq_order` key | Saved as `'ascending'` | Not saved |
| `ref_ant_idx` key | 0-indexed, saved | Not saved |
| RFI masking | Hard-coded ranges in script | CLI args only (no defaults) |
| Block SVD fill | Interpolate / nearest / zero | Interpolate / nearest / zero (same) |

### Most likely source of discrepancy

1. **Threshold** (2.0 vs 4.0): more channels flagged at 4.0, more interpolation in block mode
2. **Transit window**: auto-detect may select slightly different time range than hard-coded strings
3. **Observatory coordinates**: coordinate differences can introduce fringe-stop error (< 1 mm baseline equivalent)

---

## Delay Extraction

From the SVD gains (pure phase, unit amplitude):

```
phase_a(f) = angle(gain_a(f)) [radians]
phase_unwrapped = np.unwrap(phase_a)

# Linear fit: phase = 2*pi * f * tau + offset
slope, offset = np.polyfit(freqs_hz, phase_unwrapped, 1)

# slope has units rad/Hz
tau_seconds = slope / (2*pi)
tau_ns = tau_seconds * 1e9
```

All delays are measured **relative to the reference antenna** (ant_id=5),
which is zeroed by the gain extraction step.

The delay represents the residual cable + electronic delay after fringe-stopping
(i.e. any mismatch between assumed geometry and true geometry, plus cable lengths).

---

## Compare calibration results

Compare the residual delays from the phase fits above, using the same
reference antenna and frequency window for both solutions. Check
`n_time_averaged` and compare the rank-1 ratios to confirm both runs used
the intended data.
