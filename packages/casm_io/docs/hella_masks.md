# Hella RFI flag records and per-event masks

Hella (the CASM fork) can record, for every beam and every gulp,
the flag decisions its flagging stage made. This page specifies the record files
hella writes, the per-event mask file T3 derives from them, and the
`casm_io.candidates.hella_mask` functions that read both.

Design and rationale: casm-wiki
`decisions/2026-10-13-hella-mask-figures-and-event-folder.md`.

## Semantics

A record holds hella's **flag decisions**: which channels and which time bins
its flagging stage decided to blank. It does not hold hella's searched data, and
"blanked" is not the same as "zero in the data hella searched": the final
baseline pass standardises and subtracts a baseline after blanking, and clipping
and uint8 quantisation can create further zeros. Figures built from these
records show "hella's RFI flags applied", never "exactly what hella saw".

For one beam and one 8192-sample gulp the decisions are:

| component | granularity | decision in hella |
|---|---|---|
| `static` | channels `[flag1, flag2)` | `FLAG1` / `FLAG2` cfg keys |
| `channel_flags` | channels, with reason bits | every channel blanked by a standardisation pass or replaced by the `SPEC_MIN`/`SPEC_MAX` rule |
| `sumthreshold` | channel x `mmin`-sample bin | SumThreshold mask after growing |
| `whole_channel` | channels | SumThreshold rows with more than `blank_cnt` flagged bins |

Reason bits for `channel_flags`, one u8 per listed channel:

| bit | meaning |
|---|---|
| 0 | variance zero or non-finite in `bandpass_flag`'s standardisation |
| 1 | replaced by the `SPEC_MIN`/`SPEC_MAX` bandpass rule |
| 2 | variance zero or non-finite in SumThreshold's standardisation |
| 3 | variance zero or non-finite in the final baseline pass |
| 4 | variance zero or non-finite in a configured SCRUNCH stage's standardisation |
| 5-7 | reserved, 0 |

Only channels outside `[flag1, flag2)` are listed. The union over all passes is
recorded, so a channel blanked in any pass is listed.

The decisions depend on the whole gulp, and a channel's state can differ between
consecutive gulps, so records are per gulp and masks are assembled at full time
resolution for any window.

**SCRUNCH stages are not recorded.** Hella refuses to record (logs one error,
writes nothing) when any configured SCRUNCH stage could fire, i.e. has a
threshold below 1e5 sigma. The deployed stage has 1e6 sigma and never fires.

## Record files (written by hella)

Enabled by the hella cfg key `MASK_RECORD_DIR <dir>`, normally a line in
`deploy/hella_features.cfg`. Optional `MASK_RECORD_CHUNK_GULPS <n>` (default 420,
about one hour).

Path: `<dir>/<UTC_START>/hmask_b<beam0:03d>_g<gulp:07d>_p<pid>.hmr`, one file per
stream per chunk. `beam0` is the global index of the stream's first beam; `gulp`
is the absolute gulp number of the chunk's first gulp, `first_sample // gulp_len`,
or hella's gulp counter when alignment is not known; `pid` is the writing process.
Files are created exclusively and never overwritten, so a hella restart inside one
observation cannot replace an earlier chunk. An open chunk is named `....hmr.part`
and renamed to `.hmr` when closed. Readers read both. Retention deletes closed
`.hmr` files by age and quota. It deletes an open `.hmr.part` only as an orphan:
one untouched for more than twice the age limit has no live writer (a live writer
appends every gulp), and `t3-janitor` removes it with a warning unless a pending
trigger card pins it.

**Retention is not hella's job.** `t3-janitor` deletes closed chunks older than
24 h, keeps any chunk a pending trigger card still needs, and enforces a size
quota on the directory.

### Real-time guarantees

Recording runs off the search path. In the flag stage hella only bit-packs each
beam's SumThreshold mask on the GPU and gathers the channel flags into a
preallocated per-gulp slot; one device-to-host copy per gulp moves the slot to a
preallocated pinned host buffer if one is free. A separate writer thread encodes,
checksums and writes. Hella never waits for the writer, never allocates in the
search path, and never throws from recording. A full queue, an allocation or
write error, a full disk or stalled storage drops records; the next written
record carries the count of dropped gulps, and missing gulps read as "no record".

### Encoding

All integers little-endian, unsigned unless stated. Strings ASCII. Every
checksum is CRC-32 as `zlib.crc32`.

### File header

| field | type | value |
|---|---|---|
| magic | 4 bytes | `HMR1` |
| version | u16 | 1 |
| header_len | u32 | bytes in the header, magic and checksum included |
| utc_start | char[32] | DADA `UTC_START`, NUL padded |
| obs_offset | u64 | DADA `OBS_OFFSET` of the transfer, bytes |
| picoseconds | u64 | DADA `PICOSECONDS`, 0 if absent |
| tsamp | f64 | sample interval, s |
| bytes_per_sample | u32 | `nbeam * nchan * 2` for fp16 input |
| beam0 | u16 | global index of the stream's first beam |
| nbeam | u16 | beams per gulp record |
| nchan | u16 | 3072 |
| reserved | u16 | 0 |
| gulp_len | u32 | samples per gulp, 8192 |
| st_mmin, st_nbin, st_mmax, st_nb | u16 x 4 | SumThreshold bin (samples), bins per gulp, largest box (samples), neighbour half width; all 0 when SumThreshold is off |
| st_chi1, st_rho | f32 x 2 | thresholds |
| blank_cnt | u16 | whole-channel rule: more than this many flagged bins |
| flag1, flag2 | u16 x 2 | effective static band, flag2 exclusive; 0/0 when no SCRUNCH stage applies it |
| process_start_unix | f64 | when this hella process started |
| pid | u32 | hella process id |
| binary_md5 | char[32] | hex md5 of the running executable |
| cfg_sha256 | char[64] | hex sha256 of the cfg text below |
| cfg_len | u32 | then `cfg_len` bytes: the full effective cfg text hella parsed |
| header_crc | u32 | CRC-32 of every header byte before this field |

### Gulp records

Appended once per gulp:

| field | type | value |
|---|---|---|
| magic | 4 bytes | `GULP` |
| payload_len | u32 | bytes from `gulp_index` to the end of the beam blocks |
| gulp_index | u32 | hella's gulp counter, 0 for the first gulp read |
| first_sample | u64 | absolute sample of the gulp's first sample, from UTC_START |
| alignment_ok | u8 | 1 when `first_sample` passed the continuity checks below |
| reserved | u8 x 3 | 0 |
| n_dropped_before | u32 | gulps dropped since the previous written record |
| n_beams_searched | u16 | beams the search step that ran right after flagging this gulp went on to search (cap hits search fewer); see "Reading rules" for what this does and does not say |
| reserved | u16 | 0 |
| per-beam blocks | | `nbeam` blocks, beam0 first |
| payload_crc | u32 | CRC-32 of the payload |
| end magic | 4 bytes | `EOGR` |

A record with a bad checksum or no end magic is skipped by readers.

`first_sample = (obs_offset + transfer_bytes) / bytes_per_sample`, where
`transfer_bytes` counts the bytes hella has read from this transfer before the
gulp, never a ring block id (block ids wrap). Hella checks that
`transfer_bytes` and every block length are whole multiples of
`bytes_per_sample` and that blocks arrive contiguously; on any failure it sets
`alignment_ok = 0` for that and every later gulp of the transfer. Readers treat
`alignment_ok = 0` as no record.

Cross-check for an uninterrupted read: `first_sample` of gulp `g` equals
`obs_offset / bytes_per_sample + g * gulp_len`. hella's own search reference does not
include `OBS_OFFSET`: `samp = (first_sample(gulp 0) - obs_offset / bytes_per_sample)
- (NTIME - gulp_len) + int(maxWidth)/2 + g * gulp_len`. T2 converts `samp` to time from
UTC_START, so its event times assume `OBS_OFFSET` 0, as at a normal observation start.
Masks use the absolute `first_sample` and are unaffected.

### Per-beam block

| field | type | value |
|---|---|---|
| encoding | u8 | 0 runs, 1 bitmap |
| reserved | u8 | 0 |
| n_chan_flags | u16 | then `n_chan_flags` x (u16 channel, u8 reason bits, u8 reserved) |
| n_whole | u16 | then `n_whole` u16 channel indices |
| SumThreshold mask | | encoding 0: u32 `n_runs`, then `n_runs` x (u16 chan, u16 start_bin, u16 len_bins), covering every channel including whole-channel rows; encoding 1: `nchan * st_nbin / 8` bytes, channel-major, `numpy.packbits(..., bitorder="little")` order |

The writer picks the bitmap when runs would take more bytes, so a gulp record is
at most about `nbeam * nchan * st_nbin / 8` = 12.6 MB.

## Per-event mask file

`<event>.mask.npz` sits next to `<event>.fil` and covers exactly the fil: channel
0 = 484.375 MHz (descending), same first sample.

| key | dtype | content |
|---|---|---|
| `combined` | packed | union of the components, shape `(nchan, nsamp)` |
| `static`, `channel_flags`, `sumthreshold`, `whole_channel` | packed | each component |
| `channel_reasons` | uint8 `(nchan, ngulp)` | reason bits per channel per gulp in the window |
| `coverage` | packed `(nsamp,)` | 1 where an aligned, checksummed record covered the sample |
| `searched` | packed `(nsamp,)` | 1 where the gulp record's `n_beams_searched` reached this beam; not per-sample search coverage (see "Reading rules") |
| `meta` | JSON string | `schema` 1, shape, `sample0`, `tsamp`, `fch1`, `foff`, `beam`, gulps as `[gulp_index, first_sample, window_start, window_stop]`, record file headers used (without the cfg text), cfg sha256 |

Packed arrays use `numpy.packbits(axis=-1, bitorder="little")` and store their
unpacked length in `meta`. True means flagged. Where `coverage` is 0 the flags
are unknown, not "unflagged".

Align by sample index, never by time: `tstart` in the fil derives from the recording node's
system clock.

## API

```python
from casm_io.candidates import hella_mask

recs = hella_mask.read_records(root, utc_start="2026-10-13-18:22:38", beam=285,
                               sample_range=(4199616, 4209344))
win = hella_mask.window_mask(root, utc_start="2026-10-13-18:22:38", beam=285,
                             sample0=4199616, nsamp=9728)
win.combined.shape      # (3072, 9728) bool
win.coverage.mean()     # fraction of samples with a usable record
hella_mask.save_event_mask("261013nnuclj.mask.npz", win)
win2 = hella_mask.load_event_mask("261013nnuclj.mask.npz")
```

| function | returns |
|---|---|
| `read_file(path, *, beams=None, sample_range=None)` | `HmrFile(path, header, records, skipped)` for one `.hmr` or `.hmr.part`. `beams` is a global beam or an iterable of them (None: all 64). Raises `HmrFormatError` on a bad file header. |
| `read_records(root, utc_start, beam, sample_range=None)` | `list[GulpRecord]`, ascending `first_sample`, each holding only `beam`. `sample_range` is `(start, stop)` in absolute samples, stop exclusive; a gulp is kept when it overlaps the range. `[]` when the stream directory or the beam does not exist. |
| `window_mask(root, utc_start, beam, sample0, nsamp, *, fch1=484.375, foff=-125/4096)` | `MaskWindow` over `[sample0, sample0 + nsamp)`. Raises `FileNotFoundError` when `root` is missing. |
| `summarize(win)` | dict of `coverage`, `searched`, `flagged_fraction`, `channels_fully_flagged`, `static_channels`, `gulps` for the event summary. |
| `save_event_mask(path, win)` | writes the npz through a temporary name, then renames; returns the path. |
| `load_event_mask(path)` | `MaskWindow`; `headers` carry `cfg_text=None`. |
| `scrunch_could_fire(cfg_text)` | True when a SCRUNCH stage in the cfg text has a threshold below 1e5 sigma, or cannot be parsed. |
| `parse_file_header(buf)` | `FileHeader`, header CRC checked. |

`MaskWindow` fields: `beam`, `sample0`, `tsamp`, `fch1`, `foff`; bool arrays
`combined`, `static`, `channel_flags`, `sumthreshold`, `whole_channel`, each
`(nchan, nsamp)`; `channel_reasons` uint8 `(nchan, ngulp)`, one column per entry
of `gulps`; `coverage` and `searched`, `(nsamp,)` bool; `gulps`, a list of
`WindowGulp(gulp_index, first_sample, window_start, window_stop)` where the last two
are window sample indices of the gulp's overlap, stop exclusive; `headers`, one
`FileHeader` per distinct header. `combined` is the union of the four components.

`FileHeader` has every header field plus `cfg_text`, `path` and
`expected_first_sample(gulp_index)` (the uninterrupted-read cross-check above).
`GulpRecord` has `gulp_index`, `first_sample`, `alignment_ok`, `n_dropped_before`,
`n_beams_searched`, `beams` (list of `BeamFlags`), `header`. `BeamFlags` holds
`beam`, `chan` and `reason` (the listed channels and their reason bits), `whole`,
the SumThreshold mask as `st_runs` or `st_bitmap` as read (`st_encoding` 0 or 1),
and `st_dense(nchan, nbin)` for the bool mask.

### Reading rules

Where the format leaves a choice, the reader does the following.

- A record is skipped when its CRC fails, it has no end magic, its payload does not
  parse, or `alignment_ok` is not 1. Skips are counted in `HmrFile.skipped` (`crc`,
  `torn`, `torn_tail`, `malformed`, `misaligned`) and raise a `HellaMaskWarning`,
  except the incomplete last record of a file, which is the normal state of an open
  `.hmr.part` chunk. After a bad record the reader resynchronises on the next
  `GULP` magic.
- A file whose header fails its CRC is skipped by `read_records` with a warning.
- `searched` is True for a beam of a covered gulp when its index within the stream
  (`beam - beam0`) is below that gulp record's `n_beams_searched`, because hella
  searches beams in order from the stream's first beam and stops at the cap. It
  says whether the search step that ran right after flagging that gulp reached this
  beam. It is not per-sample search coverage: hella searches a gulp's samples over
  several consecutive steps (its rewind buffer is longer than a gulp) and skips the
  first steps of an observation. An event hella reported can sit in a gulp with
  `searched` 0, and a gulp with `searched` 1 does not mean every sample in it was
  searched. The summary's `searched` is the fraction of window samples marked.
- Where `coverage` is False every component is False and the flags are unknown.
- A gulp that appears in two files (hella restarted inside one observation) is taken
  from the file with the later `process_start_unix`. Records that overlap in samples
  without sharing a `first_sample` have their flags OR-ed.
- SumThreshold bins cover samples `[bin * st_mmin, (bin + 1) * st_mmin)` of each
  gulp, counted from that gulp's `first_sample`. A header with `st_nbin` 0 gives an
  all-False `sumthreshold`.
- `window_mask` of a window no record covers returns all-False arrays with
  `coverage` False and no gulps; `nchan` comes from the stream's header, or 3072 when
  the stream does not exist. T3 omits the npz in that case.
- `summarize` counts only channels outside the static band and only covered samples:
  `flagged_fraction` is the flagged share of those cells and `channels_fully_flagged`
  the number of those channels flagged at every covered sample.
- `meta.cfg_sha256` is the first header's cfg hash and `meta.cfg_sha256_all` lists the
  distinct hashes in order; they differ only when hella restarted inside the window.
- `read_file` and `window_mask` warn when a header's cfg text has a SCRUNCH stage
  below 1e5 sigma. Hella does not record SCRUNCH, so such a mask is incomplete.

### Reference encoder

The encoder produces the bytes the format specifies. Tests here and in casm_t3 use it
to build record files, and the fork's offline checks use it to cross-validate the C++
writer (a 64-beam file the C++ writer produced reads back and re-encodes byte for
byte identical).

```python
h = hella_mask.FileHeader(utc_start="2026-10-13-18:22:38", beam0=256, nbeam=64,
                          cfg_text="INPUT DADA\n")      # defaults are the deployed values
beam = hella_mask.BeamFlags.from_dense(256, st_mask=mask,           # (3072, 512) bool
                                       reasons={480: 1}, whole=[600])
rec = dict(gulp_index=0, first_sample=h.expected_first_sample(0),
           beams=[beam] + [hella_mask.BeamFlags(257 + i) for i in range(63)])
hella_mask.write_record_file("hmask_b256_g0000000_p1234.hmr", h, [rec])
```

| function | returns |
|---|---|
| `encode_file_header(utc_start, *, ...)` | header bytes; every keyword is a header field with the deployed default. `FileHeader.encode()` gives the same bytes. |
| `encode_beam_block(flags, nchan, st_nbin, encoding="auto")` | one per-beam block; `"auto"` takes the bitmap only when the runs are longer, `0` and `1` force an encoding. |
| `encode_gulp_record(header, gulp_index, first_sample, beams, *, alignment_ok=1, n_dropped_before=0, n_beams_searched=None, encoding="auto")` | one record, `GULP` to `EOGR`; `beams` has `header.nbeam` entries, beam0 first. |
| `write_record_file(path, header, records)` | header followed by the records (dicts of `encode_gulp_record` keywords, or `GulpRecord`s). Name the file `.hmr` or `.hmr.part`. |
