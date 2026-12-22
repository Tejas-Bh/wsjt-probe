# wsjt-probe: pipeline reference

Written 2026-12-21. This describes the code as it is now. For *why* the project exists see `README.md`
and `notes/`; for what has been *validated* see `validation/RESULTS.md`.

Contents: [1 What it does](#1-what-it-does) · [2 Setup](#2-setup) · [3 Running](#3-running) ·
[4 Configuration](#4-configuration-reference) · [5 Capture](#5-capture-capturepy) ·
[6 Per-slot processing](#6-per-slot-processing-slot_pipelinepy) · [7 The estimator](#7-the-estimator-channel_estimatorpy) ·
[8 Output files](#8-output-files) · [9 Aggregation](#9-aggregation-aggregatepy) ·
[10 Saving and reprocessing IQ](#10-saving-and-reprocessing-raw-iq) · [11 Validation tools](#11-validation-tools-validation) ·
[12 Conventions that bite](#12-conventions-that-bite) · [13 Known limits](#13-known-limits) ·
[14 Troubleshooting](#14-troubleshooting) · [15 File map](#15-file-map)

---

## 1. What it does

For every FT8 or WSPR transmission a receiver can decode, wsjt-probe measures the properties of the radio
channel the signal went through, from the raw IQ waveform rather than from the decoder's summary numbers:

- **Doppler spread** (std of the Doppler power spectrum, Hz): how fast the channel fades.
- **Doppler shift / absolute frequency** (Hz): path Doppler plus transmitter offset.
- **Drift** (WSPR, Hz/min): linear frequency change during the transmission.
- **Multipath** (WSPR): whether the Doppler spectrum has two separate components (e.g. two propagation
  modes), their separation and relative power.
- quality figures (log-likelihood gain, per-symbol SNR, alignment) used to decide which messages to trust.

The idea: the decoder tells us *what was sent*; re-synthesising the ideal waveform and comparing it with what
was received gives the channel.

```
 Kiwi / RTL-SDR ──► capture.py ──► slot (audio + IQ, UTC aligned)
                                      │
                      probe.py: submit to a worker process (never blocks capture)
                                      ▼
   slot_pipeline.process_slot:
     1 decode     wsprd (on a .c2 built from the IQ)  |  jt9 -8 (on a WAV)        -> messages, dt, Hz
     2 sample     at most max_messages_per_slot, random (unbiased)
     3 symbols    wsprcode / ft8code give the transmitted channel symbols
     4 reference  ideal baseband waveform of those symbols
     5 isolate    mix the signal to 0 Hz and low-pass it from the IQ
     6 estimate   channel_estimator.estimate_channel(rx, ref, ...)
     7 write      <out_dir>/<mode>_radar_<YYYYmmdd_HHMMSS>.json   (+ raw IQ if save_iq)
                                      ▼
   aggregate.py <out_dir> --mode wspr  ->  report + CSVs        reprocess.py -> step 1-7 again on saved IQ
```

## 2. Setup

- Python 3.11+ (`tomllib`); the project env is `env/` (Python 3.12). Packages: `numpy`, `scipy`, `pandas`
  (aggregation), `pyrtlsdr` (only for an RTL-SDR). `requirements.txt` lists them.
- WSJT-X command-line tools on `PATH` (or full paths in `[wsjtx]`): `wsprd`, `wsprcode`, `jt9`, `ft8code`.
- Submodules: `weakmon/` (supplies `weakaudio`, which creates the receiver object) and `kiwiclient/`
  (the KiwiSDR websocket client). `kiwisdr.py` does `sys.path.insert(0, "kiwiclient")`, a path relative to the
  **current directory**, so **always run from the project root**.
- A KiwiSDR with a free channel, or an RTL-SDR (`rtlsdr_source.py`, untested on hardware). The Kiwi used so
  far is GPS-locked, which is what makes absolute frequency meaningful.
- Only WSPR on 40 m (dial 7038.6 kHz) has been run over the air recently; FT8 is supported by the same code
  but on the older estimator path (see 7.6).

## 3. Running

```bash
cd /home/tejas/wsjt-probe
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 env/bin/python probe.py config.toml          # add --debug for the Kiwi log
```

- Set `OMP_NUM_THREADS=1`: otherwise each worker's BLAS spawns threads and they fight each other
  (measured: 4 CPU-minutes per trial instead of 1).
- Stop with Ctrl-C. Killing it hard can leave the Kiwi session held for about a minute (the next start then
  delivers no samples for a short while and the first slot is lost).
- Unattended run that cannot be suspended by the OS, with a time limit and its own output folder:

```bash
mkdir -p data/run1 && sed -e 's|^out_dir = "data"|out_dir = "data/run1"|' \
    -e 's|^save_iq = false|save_iq = true|' -e 's|^iq_dir = "iq"|iq_dir = "data/run1/iq"|' \
    config.toml > data/run1/config.toml
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  systemd-inhibit --what=sleep:idle --why="wsjt-probe capture" \
  timeout 8h env/bin/python probe.py data/run1/config.toml > data/run1/probe.log 2>&1 &
```

- Startup prints a 10 s source check; "audio 0 samples/s" means the receiver is not delivering. The first
  slot starts at the next 2-minute (WSPR) or 15 s (FT8) UTC boundary.
- `run.sh` is a minimal 3-hour wrapper around `probe.py config.toml`.
- Disk: JSON results are tiny; saved IQ is about 11.5 MB per WSPR slot (30 per hour, about 2.8 GB per 8 h). Slots saved
  before 2026-12-21 also contain the unused audio and are about 17 MB.
- Analysis keeps up if (seconds of analysis per slot) / `workers` < slot length. Measured: 100-200 s per WSPR
  slot with 3 workers while the machine was busy. A slot is skipped entirely (and its IQ is **not** saved)
  when `max_backlog` slots are still being analysed, so do not load the machine heavily during a capture.

## 4. Configuration reference

`config.toml` (TOML; unknown sections or keys raise an error). Defaults live in `probe_config.py`.

| section.key | default | meaning |
|---|---|---|
| `receiver.type` | `kiwi` | `kiwi` or `rtlsdr` |
| `receiver.address` | | Kiwi only: `host:port` |
| `receiver.rtl_index`, `rtl_mode`, `rtl_gain`, `rtl_lo_offset_khz` | 0, `direct`, `auto`, 0 | RTL-SDR only (`direct` = HF direct sampling; `tuner` + upconverter offset) |
| `channel.mode` | `ft8` | `ft8` or `wspr` (everything mode-specific is in `modes.py`) |
| `channel.dial_khz` | 7074.0 | USB dial frequency; FT8 40 m 7074.0, WSPR 40 m 7038.6 |
| `channel.decoder` | `wsjtx` | `wsjtx` (jt9/wsprd). `weakmon` (FT8 only) is **broken**: its module was moved to `old/` |
| `wsjtx.jt9`, `wsprd`, `ft8code`, `wsprcode` | tool names | full paths if not on `PATH` |
| `wsjtx.jt9_depth` | 3 | jt9 `-d` decoding depth |
| `wsjtx.wsprd_args` | `[]` | extra wsprd arguments, e.g. `["-d"]` for a deeper, slower search |
| `analysis.workers` | 2 | analysis processes (at most cpu_count - 1; the live runs used 3) |
| `analysis.max_messages_per_slot` | 8 | random subset if more were decoded (a random, not strongest, subset keeps path-distance statistics unbiased); `slot_total_decoded` records the true count |
| `analysis.max_backlog` | 3 | skip a slot if this many are still being analysed |
| `analysis.compute_ci` | false | spread confidence interval (legacy FT8 path only; the joint WSPR fit ignores it) |
| `analysis.out_dir` | `.` | where the JSON files go |
| `analysis.save_iq`, `iq_dir` | false, `iq` | also keep each slot's raw IQ (section 10) |

## 5. Capture (`capture.py`)

`SlotReceiver.capture_slot()` returns `(audio, iq, slot_start_utc)` for one slot. `audio` is the real USB
audio, `iq` the complex samples centred on the dial frequency (12 kHz), both aligned to the same wall clock.

- Slots are consecutive: samples read past the end of one slot are carried into the next, re-anchored to
  the wall clock every slot (the Kiwi's true sample rate is not exactly 12000/s, so counting samples alone
  would drift against UTC by seconds over hours). Fast and slow sources are both handled; a gap larger than
  5 s or 10% of the slot forces a re-sync at the next boundary and costs one slot.
- Before 2026-12-04 the loop skipped every second slot (it finished just after a boundary and then waited for
  the boundary after that). Earlier datasets have half the slots they should.
- Sample 0 is the first sample that arrived after the boundary, so it represents the RF about one network
  latency earlier than the boundary (measured offsets are absorbed by the decoder `dt` and alignment search).
- Receiver sources: `kiwisdr.py` (Kiwi websocket, GPS timestamps available as `last_gps`, not used) and
  `rtlsdr_source.py`; both are created by `weakmon/weakaudio.new()` from the descriptor built in
  `probe_config.build_card_desc`.

## 6. Per-slot processing (`slot_pipeline.py`)

`process_slot(audio, iq, slot_utc, cfg)` runs in a worker process and returns a one-line summary.

1. **Save IQ** (optional) before anything can fail.
2. **Decode.** WSPR: the 12 kHz IQ is shifted by 1500 Hz, decimated to 375 Hz and written as a `.c2` file
   (`wsjtx_io.iq_to_c2`, mirrored spectrum as wsprd expects) and `wsprd` is run on it. FT8: the audio is written
   to a WAV and `jt9 -8 -d <depth>` is run. Each decode gives message, SNR, `dt` and audio frequency `hz`
   (WSPR: `freq_mhz*1e6 - dial*1e3`).
3. **Sample** at most `max_messages_per_slot` messages with a generator seeded by the slot time.
4. **Per message:** channel symbols from `wsprcode` / `ft8code` (cached); a reference waveform with the same
   symbols (`wsjtx_io.reference_baseband`: plain continuous-phase FSK for WSPR, Gaussian-filtered for FT8) at
   0 Hz; the received IQ shifted to 0 Hz and low-passed (`isolate_iq`, 30 Hz bandwidth for WSPR, 90 Hz FT8);
   then `channel_estimator.estimate_channel`. Messages that cannot be analysed (e.g. no symbols) are written as
   `{"error": ..., "message": ...}` so failures can be classified later.
5. **Absolute frequency.** `channel.freq_hz = decoder hz + fitted shift`, referred to mid-transmission, and
   `channel.rf_freq_hz = dial + freq_hz`. See section 12 for why the shift alone is not enough.
6. **Write** `<out_dir>/<mode>_radar_<YYYYmmdd_HHMMSS>.json` (slot start, UTC).

## 7. The estimator (`channel_estimator.py`)

### 7.1 Overview

`estimate_channel(rx, ref, fs, dt, spec=..., legacy=False)` returns `{"channel", "quality", "z"}`. Mode constants
come from `modes.ModeSpec`.

1. **Alignment.** First guess `shift0 = (decoder dt + spec.dt_offset_s) * fs`, then a coarse search on a
   decimated copy over +/- `align_span_s` and a short full-rate refinement; the result is reported as
   `quality.align_offset_ms` (shift minus first guess).
2. **Pilot.** The strongest line (within `pilot_max_hz`) of `rx * conj(ref)` is removed: it is the mean frequency
   offset (transmitter + path + decoder rounding).
3. **Symbol series.** `z[k] = sum(rx * conj(ref)) / sum(|ref|^2)` over each symbol (matched integration), one complex
   channel sample per symbol (162 for WSPR, 79 for FT8).
4. **Fit.** Maximum-likelihood fit of `z ~ CN(0, Sigma)`, `Sigma[m] = sum_i P_i R_i(m) + N delta`, where each
   component `R_i` has a Gaussian Doppler spectrum (mean `fd_i`, std `sigma_i`), the symbol integration window is
   part of the model, and `N` is a free white-noise term, so noise does not inflate the spread.

### 7.2 WSPR: joint drift and optional second ray (`fit_channel`)

- The linear drift is a parameter of the likelihood (a quadratic phase `exp(j pi fdot (t - t_mid)^2)` on `z`),
  fitted together with the spectrum; it is always estimated and cannot absorb real fading. The first guess comes
  from a dechirp search (`_dechirp`).
- A second Gaussian component is tried when the single-ray fit is significant; it is accepted only if it lowers
  `-2 log L` by more than `TWO_RAY_DELTA` (15; three extra parameters). Calibration: 0 false detections in 64
  single-ray trials.
- All frequencies refer to **mid-transmission** (`quality.freq_ref == "mid"`).

### 7.3 Definitions

| field | meaning |
|---|---|
| `channel.doppler_spread_hz` | std `sigma` of the Doppler power spectrum (ITU "spread" = 2 sigma). If two rays were accepted: std of the **combined** spectrum |
| `channel.spread_single_hz` | what a single-Gaussian fit alone reports (always present for the joint fit) |
| `channel.doppler_shift_hz` | pilot + fitted mean Doppler at mid-transmission, **relative to the decoder frequency** |
| `channel.freq_hz` / `rf_freq_hz` | absolute audio / RF frequency at mid-transmission (section 12) |
| `channel.path_power` | fitted signal power (arbitrary units) |
| `channel.rays` | `null` or `[{power_frac, fd_hz, sigma_hz}, {...}]` ordered by Doppler |
| `quality.ok` | `llr > spec.llr_min` and enough symbols: **only these messages should feed statistics** |
| `quality.llr` | log-likelihood gain of "signal present" over "noise only" (single-ray value) |
| `quality.snr_sym_db` | fitted signal-to-noise ratio per symbol |
| `quality.drift_hz_per_min` | fitted linear drift; `drift_removed` = `abs(drift) > 0.03` ("drift significant") |
| `quality.two_ray`, `ray_split_hz`, `ray_power_ratio`, `delta_nll_two_ray` | multipath outcome; ratio = weaker / stronger power |
| `quality.align_offset_ms` | where alignment really was relative to `dt + dt_offset_s` |
| `quality.pilot_hz` | the pilot removed before the fit |
| `z` | `{"rms", "ri"}`: the symbol series normalised to unit RMS as interleaved real/imag (so a result can be re-fitted later without the IQ) |

### 7.4 Mode constants (`modes.py`)

| | FT8 | WSPR |
|---|---|---|
| slot / symbol | 15 s / 0.16 s | 120 s / 8192/12000 s |
| symbols / tones / spacing | 79 / 8 / 6.25 Hz | 162 / 4 / 1.4648 Hz |
| `dt_offset_s` | 0.5 (verified) | 1.0 (verified on wsprsim) |
| spread bounds `sig_min..sig_max` | 0.02..6.0 Hz | 0.005..1.0 Hz |
| `fd_max_hz` | 3.1 | 0.72 |
| `chirp_max_hz_per_s` | 0 (no drift fit) | 0.067 |
| `llr_min` | 12 | 15 (noise-only max 9.9 over 36 real-noise trials with the joint fit) |

Spreads above about a quarter of the symbol rate (WSPR 0.4 Hz, FT8 1.5 Hz) alias and read as noise.

### 7.5 Cost

WSPR: about 5 s per message for the single fit and 15-18 s with the second-ray search on a shared machine
(decoding is extra). An 8-message slot costs 100-200 CPU-seconds.

### 7.6 Legacy path

FT8 (no drift parameter) and `estimate_channel(..., legacy=True)` use the earlier method: a 4-parameter
single-ray fit, a dechirp accepted only if it improves the likelihood by `CHIRP_LLR_GAIN` (3), and an optional
confidence interval (`compute_ci`). Data collected before 2026-12-21 (including the 2026-12-21
capture, whose workers had the old code loaded) are from this path; their drift-removed shifts refer to the
transmission start and are shifted to mid-transmission by `absolute_freq_hz` / `aggregate._freq_hz`.

## 8. Output files

One JSON file per slot, a list with one entry per analysed message:

```json
{
  "mode": "wspr",
  "slot_total_decoded": 11,
  "radar_analysis": {
    "message": {"message": "EA6LA JM19 23", "snr": -17, "dt": 0.2, "hz": 1546.0, "drift_reported": 0},
    "channel": {"doppler_shift_hz": -0.01, "doppler_spread_hz": 0.04, "spread_single_hz": 0.04,
                "spread_lo_hz": null, "spread_hi_hz": null, "path_power": 1.6e5,
                "rays": null, "freq_hz": 1545.99, "rf_freq_hz": 7040145.99},
    "quality": {"mode": "wspr", "ok": true, "llr": 382.0, "snr_sym_db": 9.1, "n_symbols": 162,
                "pilot_hz": 0.2, "align_offset_ms": 46.0, "freq_ref": "mid", "joint_fit": true,
                "drift_hz_per_min": 0.12, "drift_removed": true, "two_ray": false,
                "delta_nll_two_ray": 2.0, "ray_split_hz": null, "ray_power_ratio": null},
    "z": {"rms": 451.8, "ri": [0.28, 0.54, "..."]}
  }
}
```

A failed message is `{"radar_analysis": {"error": "<repr>", "message": "<text>"}}`. Files from the legacy path
lack `freq_ref`, `joint_fit`, `spread_single_hz`, `rays` and the two-ray fields.

## 9. Aggregation (`aggregate.py`)

```bash
env/bin/python aggregate.py data/run1 --mode wspr --out run1 [--rx-grid JN58] [--bin 30min] [--min-station-msgs 3]
env/bin/python aggregate.py data/run1 --mode wspr --station EA6LA        # one transmitter's series
```

Reads `*_radar_*.json`, keeps only `quality.ok` messages for statistics (medians, bootstrap intervals), and writes
`<out>_messages.csv` (one row per message), `<out>_slots.csv`, `<out>_report.txt`, and prints the report
(`--mode` is required when a folder holds both modes; `--rx-grid`, your receiver's Maidenhead locator, enables
path-distance statistics).

Report sections:

1. counts, error text counts, failed-message categories.
2. **Binned trends**: spread per time bin, raw and station-demeaned.
3. **Frequency per bin, demeaned per transmitter.** `freq_hz` minus the transmitter's median, where a
   transmitter is a callsign plus a frequency cluster (a call is split where its frequencies are more than 2 Hz
   apart). Messages with hashed `<...>` calls get no transmitter key and are left out, because several
   transmitters pool under one label. One value per transmitter per bin so a frequent station cannot dominate.
   A common shift is unlikely to show: path Doppler has either sign per path and transmitter wander (0.2 Hz
   over hours) hides it. Prefer the next section.
3b. **Slot-to-slot frequency change** (`--pair-gap-min`, default 10): for the same transmitter in consecutive
   slots, the robust sigma, median |df| and median df of the frequency difference per bin, plus sigma by gap.
   Oscillator wander is slow, so over minutes this is mostly path variation. A dusk drop alongside the spread
   is the ionospheric signature.
4. **Multipath per bin** (joint-fit data only): fraction of messages with two rays and its interval, combined vs
   single-Gaussian spread, median ray separation and power ratio, number of stations that are mostly two-ray.
5. path distance and per-station spread statistics, WSPR drift and reported power, rank correlations, the
   most-seen stations.

Statistics are over **messages**, which are not independent (same station, same slot); treat p-values as
optimistic.

## 10. Saving and reprocessing raw IQ

`save_iq = true` writes `<iq_dir>/<mode>_iq_<YYYYmmdd_HHMMSS>.npz` (`iq` complex64, `audio` only for FT8,
`slot_utc`, `dial_khz`) before decoding. Re-run the whole pipeline on saved slots, for example after changing the
estimator:

```bash
env/bin/python reprocess.py config.toml data/run1/iq/wspr_iq_*.npz --out data/run1_reproc
```

`reprocess.py` forces `save_iq = false` and writes the same JSON layout into `--out`. The long-term plan is not to
store IQ; it is kept for testing and algorithm development.

## 11. Validation tools (`validation/`)

| tool | what it answers |
|---|---|
| `inject_test.py` | Does the real pipeline (wsprd included) recover a known channel? Scenarios `spread`, `drift`, `tworay`; white noise or the real-noise bank |
| `make_noise_bank.py` | Cuts clean windows from saved Kiwi slots into `validation/noise_bank/` (real noise for the injection; gitignored) |
| `z_sim.py` | Fast calibration of `fit_channel` on simulated symbol series (no wsprd); used to set `TWO_RAY_DELTA` |
| `noise_llr.py` | LLR of the whole estimator on noise only; calibrates `llr_min` |
| `RESULTS.md` | The measured accuracy, bias and resolution, and what is not covered |

Typical use after changing the estimator:

```bash
OMP_NUM_THREADS=1 env/bin/python validation/make_noise_bank.py data/run1/iq --per-slot 2   # once
OMP_NUM_THREADS=1 env/bin/python validation/inject_test.py --scenario spread --noise-bank validation/noise_bank
OMP_NUM_THREADS=1 env/bin/python validation/noise_llr.py --trials 36
```

Run these with at most 3 workers while a capture is running. Legacy diagnostics still in the root: `align_diag.py`
(an FT8-era alignment sweep that was meant to be called from the removed `analyze.py`), `multipath_fit.py` (an
offline FT8 two-component test, superseded by `fit_channel`), `validate_ft8sim.py` (compare the FT8 estimator with
WSJT-X `ft8sim` files).

## 12. Conventions that bite

- **Absolute frequency vs shift.** The reference tone is placed at the decoder's reported frequency, which `wsprd`
  gives to 1 Hz. `doppler_shift_hz` is therefore only the residual against that. The physical quantity is
  `freq_hz = hz + doppler_shift_hz` (WSPR since 2026-12-04). With a GPS-locked receiver it is transmitter
  frequency + path Doppler, so demean it per transmitter; do not use `doppler_shift_hz` alone.
- **WSPR `.c2` files are spectrum-mirrored** relative to ordinary USB baseband (`iq_to_c2` conjugates, `read_c2`
  undoes it). Reference tones are built in standard orientation to match our own IQ.
- **WSPR timing:** a transmission starts 1.0 s into the even minute and `wsprd`'s `dt` is relative to that
  (`dt_offset_s = 1.0`); `dt` is only given to 0.1 s, which is why `align_offset_ms` spans about +/-50 ms.
- **FT8 timing:** `dt_offset_s = 0.5` (verified); FT8's simulated "spread" is about 4 sigma, not the ITU 2 sigma.
- **Spread vs sigma:** `doppler_spread_hz` is the std of the Doppler spectrum, half the ITU "spread".
- **Frequency reference:** joint-fit data are at mid-transmission; legacy drift-removed data are at the start
  and are corrected on read.
- **Receiver sample rate:** the Kiwi's delivered rate may differ slightly from 12000/s (it reports a fractional
  rate; `kiwisdr.py` rounds it to an integer and does not resample when that equals 12000). Any such difference
  scales every audio frequency by a constant factor (parts in 10^4 would be about 0.15 Hz at 1500 Hz). It is
  constant per receiver, so it cancels when demeaning per transmitter, but it limits the absolute value.
  Not yet measured.

## 13. Known limits

- Validated only on synthetic channels (single Gaussian ray, drift, two equal rays); no real transmitter phase noise
  and no real receiver phase noise. A flat or floor-like spread on real data may be the transmitter, not the
  ionosphere; a baseline carrier or a second receiver is still needed to separate them.
- Two rays closer than about 0.12-0.15 Hz are not resolved; three or more rays are not modelled.
- Delay is not estimated: the signal bandwidth (WSPR about 6 Hz, FT8 about 50 Hz) cannot resolve HF multipath
  delay, only Doppler differences.
- The estimator is only as good as the decode: it needs `wsprd`/`jt9` to decode the message first, so very weak
  signals are never analysed.
- Slots can be lost: a re-sync after a long gap, or a skipped slot when analysis is backed up (and then the IQ is
  not saved either).
- `decoder = "weakmon"` is broken (module removed); FT8 runs only through jt9.
- RTL-SDR source untested on hardware.

## 14. Troubleshooting

| symptom | cause / fix |
|---|---|
| `source check ... 0 samples/s` | receiver not connected: wrong `host:port`, no free Kiwi channel, firewall; after a hard kill wait about a minute. `--debug` shows the Kiwi log |
| `ModuleNotFoundError: kiwi` | not run from the project root (`kiwiclient` path is relative) |
| first slot after a start has no decodes | the stream started late; the next slot is clean |
| analysis `seconds` larger than slot length x workers | too many messages or a busy machine: lower `max_messages_per_slot`, add workers, avoid other heavy jobs |
| run died overnight | the computer suspended; use `systemd-inhibit` as in section 3. Saved IQ lets you reprocess what was captured |
| `analysis backlog ... skipping this slot` | analysis cannot keep up; that slot is lost |
| decoded 0 on every slot | wrong dial frequency or band closed; check the audio level and `wsprd` on a saved file by hand |
| `aggregate.py: pass --mode` | the folder contains both FT8 and WSPR results |

## 15. File map

Live code: `probe.py` (entry point), `probe_config.py` (config), `modes.py` (per-mode constants), `capture.py`,
`kiwisdr.py`, `rtlsdr_source.py` (receivers), `slot_pipeline.py`, `wsjtx_io.py` (WSJT-X glue, `.c2`, references),
`channel_estimator.py`, `aggregate.py`, `reprocess.py`.
Validation: `validation/` (section 11). Research notes: `notes/`. Results: `validation/RESULTS.md`.
Legacy diagnostics: `align_diag.py`, `multipath_fit.py`, `validate_ft8sim.py`.
Retired code (gitignored): `old/` (the pre-refactor weakmon-only path: `main.py`, `slot_worker.py`, `analyze.py`,
`ft8_receiver.py`, `mode_base.py`, the radar/ambiguity experiments in `tools/` and `watterson/`).
Outputs in the root (`wsjt_probe_*.csv`, `wsjt_probe_report.txt`) are leftovers of an earlier aggregation run;
`data/` (gitignored) holds captures.
