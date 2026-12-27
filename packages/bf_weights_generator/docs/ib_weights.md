# Incoherent-beam (IB) weights

## HDF5 format

An IB HDF5 file stores a `uint8` mask in `weights_int8` with shape
`(n_chan, 132)`. Each row covers the raw SNAP input slots for one channel.
Active inputs use 1 and inactive inputs use 0. The IB is a single power sum,
so the mask has no beam axis.

The root `format_type` attribute is `int8_incoh_bf_weights` for IB and
`int8_snap_weights` for CB. The DADA format check rejects a mismatched tag.
If a legacy file omits the tag, it warns and continues with the payload checks.

## Make the mask from a CB file

```bash
python -m bf_weights_generator.ib_from_cb /path/to/weights_cb.h5 /path/to/weights_ib.h5
```

The mask is 1 on every input that the CB file marks active. The input numbers
are `12 * snap + adc`, read from `array_config/packet_idx` in the CB file, so
both files always use the same antennas. They are not CB slots: on a dual-pol
layout two inputs share one slot, and boards above input 63 are included. Make
a new mask for each new CB file.

## DADA file format

A DADA file holds a 4096-byte ASCII header padded with NUL bytes, followed by
the weight data for one 512-channel subband. The header holds these fields.

```
FILE_SIZE <data_bytes>
RESOLUTION <data_bytes>
UTC_START <YYYY-MM-DD-HH:MM:SS>
NBIT 8
SCALE <value>
```

`SCALE` divides the detected output power in bfcorr. Use 8064 for CB and 32 for
IB when `BFCORR_BF_SCALE_FACTOR=8`. See the [scaling rule](int8_weights.md#hdf5-quantization-and-dada-output-scaling).

## DADA API

`bf_weights_generator.weights_dada` provides four public functions.

| Function | Behavior |
|---|---|
| `build_header(file_size, utc_start, scale, nbit=8)` | Builds the padded header. Pass the payload byte count, a UTC timestamp in the format above, and a positive integer divisor. |
| `write_dada_file(path, header, data_bytes)` | Writes the header followed by the payload bytes. Replaces an existing file at that path. |
| `local_staged_name(kind, stream_id)` | Returns `direct.dada.<stream>` for `"cb"` or `direct_ib.dada.<stream>` for `"ib"`. Stream IDs range from 0 to 5. |
| `load_ib_weights(ib_h5_path, expected_n_chan)` | Loads the IB mask after checking its format tag, shape `(expected_n_chan, 132)`, and `uint8` dtype. |

Write the first subband of a 3072-channel IB file to the current directory.

```python
from bf_weights_generator.weights_dada import (
    SUBBAND_WIDTH, build_header, load_ib_weights, local_staged_name, write_dada_file,
)

mask = load_ib_weights("/path/to/weights_ib.h5", expected_n_chan=3072)
payload = mask[:SUBBAND_WIDTH].tobytes()
header = build_header(len(payload), "2026-12-22-00:00:00", scale=32)
write_dada_file(local_staged_name("ib", 0), header, payload)
```

Use `casm-deploy-weights` in casm-services (`packages/casm_t2/docs/deploy-weights.md`) to deploy an IB product. See the [paired CB/IB example](recipes.md#preview-deployment).
