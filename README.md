# wsjt-probe: introduction
*Note: the other markdown files in this repository (located in notes/) contain more detailed descriptions of how I plan to go about this.*

Opportunistic remote sensing is the process of collecting data without contact using __existing infrastructure__.

From my research, the use of __most__ ground systems for this purpose has been limited to:
1. Using metrics that come with the transmitted channel state information of the signal or can be calculated after the fact (e.g., SNR, RSL, link availability)
2. Proprietary waveforms that can't be analyzed __easily__ and precisely any further than broad statistics

These limiting factors have been the subject of research in __ionospheric__ propagation and characterization.

Particularly, HamSCI has been able to deploy receivers that use well-known time signals and reconstructable WSPR measurements as methods of ionospheric remote sensing from the ground.

The use of open-source amateur modes and time signals is justified by the ability of detailed waveform analysis given (e.g., phase, frequency/doppler shift).

Existing WSPR networks intentionally compress received waveforms into a small set of robust observables (SNR, Doppler, frequency drift). This project investigates whether additional physically meaningful observables can be recovered by operating directly on the received IQ waveform prior to decoder reduction, __allowing for technology that can be used across ionospheric and tropospheric channels__.



---

The closest thing I've found from my research is __commercial microwave links__, which use information from microwave cell transmission and reception.

However, since these modes are proprietary, they don't allow for detailed waveform-level analysis.

__This is where I believe amateur radio modes could be used__.

## Acknowledgements
__weakmon__ is used for encoding and decoding FT8 signals.
__kiwiclient__ is used for connection to KiwiSDR.

## Running it and further documentation
- `docs/PIPELINE.md`: how the pipeline works, how to run it, configuration, output format, aggregation,
  reprocessing saved IQ, conventions, known limits, troubleshooting, file map.
- `validation/RESULTS.md`: what has been validated (and what has not), with the commands to reproduce it.
- Quick start (from the project root): `OMP_NUM_THREADS=1 env/bin/python probe.py config.toml`, then
  `env/bin/python aggregate.py <out_dir> --mode wspr`.
