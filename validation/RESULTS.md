# Estimator validation by injection (wsjt-probe, WSPR)

Last updated 2026-12-21. Reproduce with the commands under each section. Raw per-trial results are the
`validation/inject_*.csv` files; the console summary of the real-noise campaign is
`validation/campaign_real_noise.log`.

## Question

Can the pipeline (`wsprd` decode -> `wsprcode` symbols -> alignment -> pilot/drift removal ->
maximum-likelihood Doppler fit) recover a channel whose Doppler shift, Doppler spread and drift are
known exactly? This separates "the estimator cannot see it" from "the ionosphere is not changing".

## Method

`validation/inject_test.py` builds a 120 s slot (noise + one injected WSPR transmission with a known
channel) and calls the real `slot_pipeline.process_slot`, `wsprd` included. A trial `wsprd` cannot
decode is counted as undecoded, not dropped. SNR is quoted in 2500 Hz as WSPR does.

Channel model: each ray is Rayleigh fading with a Gaussian Doppler spectrum (std `sigma`, mean offset
`m`, power fraction `p`), plus an optional linear drift of the whole signal. Truth the estimator is
compared with:

    sigma_eq = sqrt( sum p_i (sigma_i^2 + m_i^2) - (sum p_i m_i)^2 )    std of the combined spectrum
    freq     = f_sig + sum p_i m_i + drift * (time at mid-transmission) absolute audio frequency

Noise is either synthetic white Gaussian, or REAL Kiwi noise (`validation/make_noise_bank.py`): clean
windows cut from saved Kiwi slots, mixed to the WSPR audio position and scaled by their measured local
noise density. The Kiwi's noise in clean windows is near-Gaussian and white (kurtosis 3.0-3.1, no line
above 1 dB), so the two noise types agree.

## Results with the ORIGINAL estimator (before the drift and two-ray work, 2026-12-21)

### 1. Spread recovery (single ray, no drift)

`python validation/inject_test.py --scenario spread --reps 4 --noise-bank validation/noise_bank`

| true spread (Hz) | recovered median, real Kiwi noise (Hz) | white noise (Hz) |
|---|---|---|
| 0 (pure carrier) | 0.005 (the lower bound of the fit) | 0.005 |
| 0.02 | 0.019-0.020 | 0.017-0.019 |
| 0.05 | 0.048-0.052 | 0.047-0.049 |
| 0.10 | 0.097-0.103 | 0.098-0.100 |
| 0.20 | 0.199-0.204 | 0.205-0.211 |
| 0.40 | 0.35-0.47, scattered | about 0.35 |

72 of 72 decoded at SNR -12, -18 and -24 dB, with no dependence on SNR. Median absolute error of the
absolute frequency (decoder Hz + fitted shift): 0.001-0.016 Hz up to 0.2 Hz spread, 0.03 Hz at 0.4.
Spreads near the symbol-rate Nyquist limit (0.73 Hz; the fit is unreliable above about half that)
degrade, as expected.

### 2. Drift removal

`python validation/inject_test.py --scenario drift --reps 3 --noise-bank validation/noise_bank --snr=-15,-22 --sigma 0.03,0.1`

- No drift: removal never applied (0 of 12), spread unbiased (0.033 and 0.030 against a true 0.030;
  0.095 and 0.097 against 0.100). The "dechirp absorbs real fading" worry did not materialise.
- Drift 0.15 Hz/min or more: always detected; estimated 0.11-0.14 for a true 0.15, 0.42 for a true 0.40.
- Drift 0.05-0.15 Hz/min: the removal is gated by a likelihood gain of 3 and was often skipped; when
  skipped the spread read 10-20% high (0.115 for a true 0.100). This is where typical real WSPR drift
  sits (median 0.12 Hz/min in the first night's data), so it adds transmitter-dependent scatter.

### 3. Two rays (ordinary/extraordinary-like): a bias in the single-Gaussian model

`python validation/inject_test.py --scenario tworay --reps 3 --noise-bank validation/noise_bank --snr=-15,-22`

Two equal-ish rays, each sigma 0.03 Hz, separated by the listed amount:

| ray separation (Hz) | true combined spread (Hz) | reported (Hz) |
|---|---|---|
| 0.1 | 0.058 | 0.051-0.055 |
| 0.2 | 0.104 | 0.068-0.081 |
| 0.4 | 0.201 | 0.117-0.146 |

The reported spread still rises with the true spread, so trends survive, but they are compressed by a
third or more once the spectrum is two-lobed, and the existence of two modes is invisible. This is the
main motivation for the two-component fit.

## What these tests do NOT cover

- Receiver phase noise / clock jitter (only visible on a real carrier). The Kiwi is GPS-locked, but
  that has not been measured.
- Transmitter phase noise (may set a floor near 0.05 Hz for cheap WSPR transmitters; untested).
- Non-Gaussian or time-varying fading beyond the two-ray case; amplitude-dependent AGC action on the
  signal itself; interference inside the signal bandwidth.
- Anything about whether a measured Doppler is the ionosphere or something else: a baseline carrier or
  a second receiver is still needed for that.

## Real-data notes

- 2026-12-21: the strongest lines in the Kiwi passband were transient (a 34 dB line at -601 Hz for two
  slots, then gone), so there is no steady in-band carrier to use as a free baseline.
- `doppler_shift_hz` alone is only a residual against `wsprd`'s 1 Hz-resolution frequency; the absolute
  frequency is `freq_hz` (stored since 2026-12-04; recomputed by `aggregate.py` for older files). With the
  GPS-locked Kiwi, demean it per transmitter.

## Results with the joint drift + two-ray estimator (2026-12-21, `channel_estimator.fit_channel`)

What changed: the linear drift is now a parameter of the likelihood (always fitted, quadratic phase about
mid-transmission) instead of "dechirp, keep if the likelihood gain exceeds 3"; a second Gaussian Doppler
component is accepted only if it lowers -2 log L by more than `TWO_RAY_DELTA` = 15 (3 extra parameters);
the headline `doppler_spread_hz` is then the std of the COMBINED spectrum, with the single-Gaussian value
kept as `spread_single_hz`, and `rays`, `ray_split_hz`, `ray_power_ratio` recorded. Frequencies now refer
to mid-transmission (`quality.freq_ref == "mid"`). FT8 still uses the old path (`legacy`).

Calibration on synthetic symbol series (`validation/z_sim.py`, no wsprd; hundreds of trials):

- Single ray, 64 trials: spread unbiased (0.028-0.030 for a true 0.030, 0.099-0.102 for 0.100), drift error
  about 0.01 Hz/min, false two-ray detections 0/64 (second-ray gain: 90th percentile at most 7.7 against the
  threshold 15, so there is margin; a lower threshold could be tried with more trials).
- Noise only, 120 trials, 5-parameter fit: LLR 99th percentile 10.1, max 14.4.
- Two rays (each sigma 0.03 Hz, powers 0.55/0.45), 6 trials per cell:

| ray separation (Hz) | detected at -15 / -22 dB | combined spread true -> estimated | single-Gaussian would say |
|---|---|---|---|
| 0.08 | 0/6, 0/6 | 0.050 -> 0.041-0.045 | 0.041-0.045 |
| 0.15 | 4/6, 2/6 | 0.080 -> 0.063-0.080 | 0.056-0.061 |
| 0.25 | 6/6, 6/6 | 0.128 -> 0.127-0.128, separation 0.25 | 0.076-0.091 |
| 0.40 | 6/6, 6/6 | 0.201 -> 0.200-0.203, separation 0.40 | 0.116-0.140 |

  Resolution limit: about 0.12-0.15 Hz separation for two 0.03 Hz rays (roughly 4 sigma).

Full-pipeline check (`validation/inject_test.py`, wsprd included, REAL Kiwi noise):

- Noise-only LLR through the whole estimator (alignment search included), 36 trials: p99 9.6, max 9.9, none
  above `llr_min` = 15. The gate stays at 15.
- Drift (sigma 0.03 and 0.1, drift 0 / 0.05 / 0.15 / 0.4 Hz/min, SNR -15 and -22), 48 trials, all decoded:
  recovered drift 0.05 / 0.15 / 0.39-0.40 (true 0.05 / 0.15 / 0.40), spread 0.026-0.034 for a true 0.030 and
  0.090-0.112 for a true 0.100. The earlier +10-20% bias at drift 0.05-0.15 is gone.
- Two rays (separation 0.1 / 0.2 / 0.4, 18 trials): combined spread 0.051-0.055 / 0.103-0.106 / 0.200-0.204 for
  a truth of 0.058 / 0.104 / 0.201 (the old estimator said 0.051-0.055 / 0.068-0.081 / 0.117-0.146).
- Spread regression (sigma 0 to 0.2, 20 trials): unchanged from the old estimator (0.020 -> 0.020, 0.050 ->
  0.049-0.052, 0.100 -> 0.101-0.112, 0.200 -> 0.199-0.204; the 0.200 / -24 dB case had a 0.042 Hz frequency error,
  2 trials).

Cost: about 5 s per message for the single fit and 15-18 s with the two-ray search, measured on a machine
shared with the live capture; the likelihood uses a 4-point-per-half window quadrature (error 3e-4 of the
signal power vs the 16-point rule).

Still untested: two rays of unequal width, three or more rays, a ray weaker than about 0.3 of the total power,
time-varying (non-stationary) fading inside one transmission, and real transmitter phase noise.

## First comparison on real data (2026-12-21, one saved slot, 8 messages, old vs joint estimator)

`reprocess.py` on `wspr_iq_20261221_152200.npz`. Anecdotal (one slot), but consistent with the injection results:

- M7IAF: spread 0.173 (old, drift ignored) -> 0.065 (joint, drift -0.18 Hz/min). The old estimator inflated the
  spread of a drifting transmitter by about 2.7x; this is larger than the 10-20% seen in the injection test
  because that test only covered drifts of 0.05-0.15 Hz/min at moderate spreads.
- G4HSB (+1 dB, strong): flagged two-ray, separation 0.19 Hz, power ratio 0.27, combined spread 0.180 against 0.105
  from the single-Gaussian fit.
- Absolute frequency at mid-transmission moved by up to 0.14 Hz for drifting transmitters. The per-transmitter
  frequency scatter measured on the old-estimator data (about 0.15-0.23 Hz) therefore includes estimator error and
  should be re-measured after reprocessing before it is read as ionospheric.

## Full overnight run, joint estimator (2026-12-21, 14:44-22:38 UTC, Kiwi in Central Europe, 40 m WSPR)

All 237 saved slots reprocessed with `reprocess.py` (3 shards, about 5.5 h); 211 slots decoded something. 787 messages,
699 pass the quality gate, no analysis errors. Aggregated per hour with `aggregate.py --mode wspr --bin 60min`.

Spread (the dusk signal):
- Median spread 0.082-0.089 Hz at 14:00-16:59, 0.048-0.062 Hz from 17:00 to 22:59 (about 30% lower).
- Station-demeaned: +0.02 to +0.03 Hz in the afternoon bins (CIs exclude 0), about 0 from 17:00. Spearman of
  station-demeaned spread against time: rho = -0.21 (n = 632, p ~ 1e-7, optimistic: messages are not independent).
- Lower envelope (p10 over stations) 0.05 -> 0.03-0.04 Hz. Spread vs reported SNR: rho = 0.05, so this is not an
  SNR floor effect. Median SNR fell from -16 to -25 dB around 17:00 and recovered to about -18 dB by 22:00;
  the spread stayed low throughout.

Multipath: two-ray fraction 0-10% per hour (CIs wide, no dusk trend); 1 of 61 stations two-ray in more than half
its messages; rays typically 0.2 Hz apart, ratio 0.3-0.5. Multipath changes the combined spread only slightly on
these paths (median 0.082 vs 0.079 single-Gaussian in the 15:00 bin).

Absolute frequency (freq_hz demeaned per transmitter):
- The first aggregate pooled hashed `<...>` calls under one label and gave a 0.41 Hz scatter and a -0.57 Hz
  outlier at 18:00. `tx_segments` now leaves hashed-call messages out of the demeaning.
- After that fix: 30 transmitters, scatter std 0.24 Hz (robust, MAD-based 0.17 Hz), hourly means all
  consistent with zero (CIs about +-0.2 Hz). No common dusk shift is visible.
- The scatter does not fall with symbol SNR (robust 0.19 / 0.12 / 0.15 Hz for low / mid / high), so it is not
  estimator noise; it grows with |drift| (0.10 / 0.21 / 0.21 Hz for low / mid / high), and 10% of messages are more
  than 0.5 Hz from the transmitter's median. This looks like transmitter frequency wander (free-running oscillators,
  warm-up, and drift within the 110 s) rather than path Doppler. The path Doppler is below it.
- Reading a path Doppler off absolute frequency needs a reference carrier that does not wander (the DCF77 idea,
  not yet implemented), or many more messages per transmitter.

## Follow-up checks on the overnight run (2026-12-21)

Is the spread drop a selection effect of fewer spots (6.2 spots/slot before 17:00, 2.6 after)?
- Stations seen in both periods (>= 3 ok messages each, plain callsigns, 7 stations): median spread fell for all 7
  (day median 0.127 -> night 0.053 Hz; Wilcoxon p = 0.016). The same stations narrowing rules out "only quiet stations
  survive at night" as the whole story. n is small.
- Strong messages only (symbol SNR above the median): 0.096 -> 0.060 Hz, so it is not just weak spots disappearing.
- Not ruled out: selection within a station (a weak path may only decode in its quieter moments at night).
- Spread vs symbol SNR within a period: rho = 0.33 (day), 0.19 (night). Spread vs reported SNR was about 0 globally,
  so this needs a look (a spread-dependent bias in snr_sym_db, or real: stronger signals come from more
  disturbed, multi-mode paths).

Frequency: consecutive-slot differences of the same transmitter (dt <= 10 min, 144 pairs; robust sigma of the
difference): 0.29 Hz before 17:00 vs 0.14 Hz after. The difference grows with the gap (0.11 / 0.18 / 0.27 Hz for
gaps of <= 4 / 4-10 / 10-30 min), so part of the "transmitter wander" is path variation on minute timescales,
and it quietens at dusk in step with the spread. Mean frequency across transmitters cancels because path Doppler
has either sign per path.

## Spread vs symbol SNR: selection by the quality gate (2026-12-21)

On the overnight data spread correlated with `snr_sym_db` (Spearman 0.35 overall, 0.38 day, 0.21 night) but not with the
decoder's reported SNR (0.05; flat in every decoder-SNR bin). `validation/snr_spread_sim.py` (single ray, no drift,
12 trials per cell; logs `snr_spread_sim.log`, `snr_spread_sim_low.log`) shows:
- `snr_sym_db` does not depend on the true spread (e.g. 18.4 / 18.4 / 17.8 / 18.2 dB for true sigma 0.02 / 0.05 /
  0.10 / 0.20 at -14 dB in 2500 Hz).
- The spread estimate is unbiased down to snr_sym of about +2 dB (0.019 / 0.052 / 0.095 / 0.189 Hz for true 0.02 /
  0.05 / 0.10 / 0.20 at -30 dB).
- Below about -2 dB the quality gate (llr >= 15) selects against wide spreads: at -34 dB in 2500 Hz (snr_sym
  about -2 dB) 4/12 of sigma = 0.20 pass, 12/12 of narrower ones; at -38 dB 0/12 and 1/12 pass for 0.20 and 0.10.
  The estimator is not biased; the surviving messages are the narrow ones. That creates a positive spread-snr_sym
  correlation at the low end.
- In the real data 169 of 699 ok messages have snr_sym <= 0 dB (70 day, 99 night), with a median spread 0.049 Hz
  in both periods. Restricting to snr_sym > 2 dB (unbiased range) the dusk drop remains: median 0.095 -> 0.060 Hz
  (231 vs 186 messages, Mann-Whitney p ~ 1e-19; station-demeaned +0.013 -> -0.013). The correlation with snr_sym in
  that range is 0.12.
- Conclusion: the dusk narrowing is not a gate or spot-rate artifact. The spread numbers for messages with
  snr_sym <= 0 dB should be read as an upper bound on what the gate allows through; the pipeline's per-message
  spread is still fine, but population means over low-snr_sym messages are biased low. Use snr_sym > 2 dB when
  comparing populations.

Open: for the same decoder SNR (-17 to -21 dB) the real data has snr_sym about 2-4 dB where this simulation gives
10-14 dB. The 7-10 dB offset is not explained (candidates: wsprd's SNR reference, non-white Kiwi noise across the
2500 Hz band, loss in alignment/pilot, power in the fading not captured). It does not change the conclusions above,
which use snr_sym only as a relative axis.

## Transmitter stability screen and Pruhonice ionosonde comparison (2026-12-21 run)

Transmitter stability (slot-to-slot frequency change, gap <= 10 min, >= 4 pairs, 10 transmitters, ok messages):
robust sigma of the difference 0.04 Hz for VA1XX (4 pairs) and TA4/G8SCU (7 pairs); every other transmitter 0.15-0.64 Hz
(EB1A 0.151 over 51 pairs at snr_sym -0.7 dB, PA3AAW 0.19, EA6LA 0.16). Two candidates for a disciplined oscillator,
both with too few pairs to say; the rest are not usable for an absolute shift at the 0.1 Hz level. A longer run
would be needed to confirm TA4/G8SCU.

Pruhonice (URSI PQ052, 50.0 N 14.6 E, DPS-4D) autoscaled foF2 / hmF2, GIRO DIDBase `fastchar/getbest`, 5-min cadence,
confidence score >= 60, 30-min medians. Data: GIRO DIDBase, CC-BY-NC-SA 4.0; credit the PQ052 data provider and the
Lowell GIRO Data Center when publishing (rules of the road: https://ulcar.uml.edu/DIDBase/RulesOfTheRoadForDIDBase.htm).

    bin(UTC)  foF2   hmF2   | spread (snr_sym>2) med  n
    14:30     4.93   213    | 0.11  36
    15:00     4.45   202    | 0.09  63
    15:30     3.30   217    | 0.09  64
    16:00     2.95   239    | 0.10  48
    16:30     2.70   284    | 0.09  20
    17:00     2.92   272    | 0.04   8
    17:30     2.92   285    | 0.06  12
    18:00-20:30 2.85-3.47  240-283 | 0.05-0.07
    21:00-22:30 2.9-3.9    279-324 | 0.05-0.07

The F2 layer collapses between 14:30 and 16:30 (foF2 4.9 -> 2.7 MHz, hmF2 about 205 -> 285 km) and the spread drops
at 17:00, 30-60 min later, at the same time as the reported-SNR minimum (-25 dB). Spearman of 30-min spread vs hmF2:
-0.51 (n = 17, p = 0.036, bins are autocorrelated); vs foF2: 0.11 (not significant; both are steps, not trends).
Reading: consistent with the daytime-to-night transition, with a lag that could be geometry (the paths' reflection
points are west and north of Pruhonice, where sunset is later) and bin sizes of 8-22 messages after 17:00. A single
ionosonde is not a measurement of these paths; this supports the timing of the drop but does not confirm the cause.
The later hmF2 rise at 21:00 has no counterpart in spread.

HamSCI WSPRSonde (from HamSCI pages, self-reported, not independently checked): GPS-disciplined multiband WSPR
transmitter (WSPRSonde-8, Turn Island Systems; Leo Bodnar GPSDO), about a dozen running 24/7 as of June 2025, with 10
more planned across North America; also installed at the WWV/WWVH sites for Doppler comparison. With both ends locked,
frequency deviation is attributable to propagation. Sources: https://hamsci.org/node/987,
https://hamsci.org/sites/default/files/pages/hamsci_workshop_2024/posters/P17_Robinett_WSPRSonde_WSPRDaemon.pdf

## Second receiver, pre-dawn to morning, and same-distance checks (2026-12-28)

Capture: Roth, Bavaria (JN59MF), KiwiSDR with a discone, GPS good (8 satellites), 40 m WSPR, 02:50-09:56 UTC, 207 slots
saved, 802 decoded messages analysed, 685 ok (85%). A different receiver from the Dec 21 run (Gerwisch), so the two
runs are separate datasets, not one series. Waldheim (the proxy Kiwi) refused connections after about an hour on
Dec 27 and again on Dec 28, so it contributed only 22 slots on Dec 27 (01:52-02:48 UTC, no TI4JWC). The probe code was
unchanged from the Dec 21 reprocessing, so the saved output was aggregated directly. Run: `aggregate.py --mode wspr
--bin 60min --rx-grid JN59MF`.

TI4JWC and WW0WWV: none decoded in 02:50-09:56 UTC (priority_calls were set, so a decode would have been kept). The
discone (receiver SNR 10 dB) probably could not hear TI4JWC at about -22 dB. One night does not exclude propagation.

Binned spread (60 min, median over ok messages, Hz): 0.027-0.029 at 02:00-04:00, 0.086 at 05:00 (14 messages, 5
stations), 0.041-0.051 from 06:00 to 09:00. Within-station slot-to-slot frequency sigma: 0.04-0.06 Hz at 03:00-05:00,
0.24-0.30 Hz at 07:00-09:00 (6-34 pairs per bin; the daytime nearby stations include some that wander by themselves, e.g.
OK2JO, I0LYO, DB1IAT at 0.5-1.0 Hz). Two-ray fraction 5-7% after sunrise; none of 64 stations is two-ray more than half
the time. Spread vs reported SNR rho = 0.02.

Same-distance checks (ok messages with a distance; night = 02:00-04:59, day = 06:00-09:59 for Roth; afternoon =
14:00-16:59, evening >= 17:00 for Dec 21 re-aggregated with `--rx-grid JO62`, an approximate grid for Gerwisch):

    run      band    snr_sym   period A (n, stn) med    period B (n, stn) med    p msgs   p stn    shared stn
    Roth     1-2k    all       night 28, 7   0.031      day 70, 22   0.050       0.001    0.048    6 (2 narrower by day)
    Roth     1-2k    >= 2 dB   night 11, 6   0.045      day 45, 18   0.049       0.16     0.31     4 (3 narrower by day)
    Dec 21   1-2k    all       aft 140, 36   0.091      eve 266, 24  0.053       1e-17    1e-5     17 (15 narrower in eve)
    Dec 21   1-2k    >= 2 dB   aft 99, 33    0.102      eve 137, 21  0.057       3e-16    3e-5     15 (14 narrower in eve)
    Dec 21   1-4k    >= 2 dB   aft 101, 34   0.104      eve 168, 25  0.060       2e-14    1e-4     16 (15 narrower in eve)

Roth coverage limits the comparison: every night message came from >= 1000 km, and almost every day message from <
1000 km, so only the 1-2k band has both. Median snr_sym there is 0.8 dB at night and 3.3 dB by day, i.e. below the
+2 dB at which the quality gate starts favouring narrow spreads (see the SNR section above); with snr_sym >= 2 dB the
night-day difference disappears (0.045 vs 0.049 Hz, 11 night messages from 6 stations). Daytime spread does not depend
on distance (Spearman 0.08, p = 0.07), so path length alone does not explain it either. Reading: the Roth post-sunrise
rise is not established; it may be gate selection plus few night messages. The Dec 21 dusk drop survives both the
same-distance band and the symbol-SNR cut (median snr_sym 6.6 vs 6.2 dB, 14 of 15 shared stations narrower in the
evening) and stays the stronger result. Wanted next: more usable night data at snr_sym >= 2 dB (a quieter antenna or
more nights), and the Pruhonice comparison for any run whose trend survives these checks.

## Roth, second night (2026-12-29, 05:56-09:58 UTC) and Waldheim partial

Capture: Roth, Bavaria (JN59MF), same receiver and config as Dec 28, 40 m WSPR, 118 slots with IQ saved, 112 with decodes,
725 messages analysed, 619 ok (85%); with `--min-snr-sym 2` 304 are kept. No failed connects, no skipped slots. Waldheim
(proxy Kiwi) was tried first and delivered 05:22-05:48 UTC (14 slots saved, 7 with decodes), then the proxy refused
connections again, so Roth was started at 05:56 UTC. The Waldheim partial is too short to analyse alone. TI4JWC and
WW0WWV: none decoded on either receiver (priority_calls were set).

This run has no night half, so the night-vs-day check could not be repeated. Instead, early morning (06:00-08:00 UTC) vs
later morning (08:00-10:00 UTC), at matched distance, for both Roth nights (ok messages with a distance):

    night   band       snr_sym   06-08 (n, stn) med    08-10 (n, stn) med    p msgs   p stn    shared stn (wider later)
    Dec 29  500-1000   all       107, 33  0.037        120, 34  0.058        0.001    0.027    23 (16)
    Dec 29  500-1000   >= 2 dB   56, 26   0.053        66, 24   0.076        0.003    0.007    14 (12)
    Dec 29  0-500      all       46, 19   0.032        235, 49  0.054        0.001    0.023    18 (11)
    Dec 29  0-500      >= 2 dB   17, 14   0.055        115, 41  0.074        0.14     0.14     13 (6)
    Dec 29  1000-2000  >= 2 dB   31, 19   0.052        12, 5    0.149        0.001    0.015    2 (2)
    Dec 28  500-1000   all       118, 29  0.045        132, 35  0.050        0.45     0.86     20 (11)
    Dec 28  500-1000   >= 2 dB   62, 25   0.059        84, 25   0.063        0.53     0.88     14 (8)
    Dec 28  0-500      all       40, 10   0.043        196, 43  0.044        0.50     0.46     9 (4)

Hour-by-hour medians (all ok messages, Hz) agree at 06:00 and 09:00 UTC (Dec 28 / Dec 29: 0.042 / 0.037 and 0.051 / 0.050)
but differ at 08:00 (0.041 / 0.060); at 07:00 they are 0.045 / 0.034. 76 stations were heard on both nights; their
median spreads are weakly correlated (Spearman 0.28, p = 0.015). Slot-to-slot frequency sigma is 0.18-0.33 Hz in every
bin of the Dec 29 run (23-28 pairs per bin), with no clear time pattern; as before this is dominated by transmitter
wander.

Reading: on Dec 29 the spread rises after about 08:00 UTC and the rise survives the symbol-SNR cut at 500-1000 km (12 of
14 shared stations wider, p = 0.007 by station). On Dec 28, same receiver, same hours and the same distance band, there is
no rise. The 1000-2000 km differences rest on 12 messages from 5 stations or fewer. So the morning rise is seen on one
night of two and is not established as a daily sunrise effect; the Dec 21 dusk drop remains the only result that is robust
to both the same-distance and symbol-SNR checks. Open: more nights (ideally including the pre-dawn half), and ionosonde
data for the nights that show a transition.

## Montana, GPS-locked WW0WWV on one path (2026-12-30, 02:04-15:30 UTC)

Capture: EurekaSDR #2, Montana (DN28, `sdr2.eurekasdr.org:8074`), 40 m WSPR, 324 slots with IQ saved, 305 with decodes,
1,596 ok messages (`aggregate.py --rx-grid DN28`). Gap of about 35 min (02:49-03:24 UTC) from stalled restarts, a few
single missing slots, 3 stall events in total, none after 03:24. Two earlier US attempts gave nothing usable: Westminster,
CO (3 h, 279 messages, no WW0WWV; 84 km from Fort Collins, probably inside the 40 m skip zone, not confirmed) and Alberta
(stalled on every slot, no IQ).

WW0WWV (Fort Collins, DN70, 1189 km median path) is the one GPS-disciplined transmitter we have a nominal frequency for
(7040050.130 Hz, from the HamSCI/Robinett post; not independently verified, nor is the Kiwi's own frequency accuracy).
152 spots, 135 quality ok, 23 two-ray. Deviation = `rf_freq_hz` - 7040050.130 Hz, ok spots only unless noted:

    window (UTC)    n   median snr   deviation range (Hz)    median spread (Hz)   note
    02:00-03:00    16      +0.5      -0.18 .. +0.06          0.038                smooth fall of 0.24 Hz in 16 min
    03:50-04:30    14      -21       +0.07 .. +0.12          0.054                weak
    04:30-06:00    23      -15       -0.09 .. +0.06          0.048                fell to -0.09 at 04:56, then flat
    08:10-09:35    32      -3.5      -0.95 .. +0.80          0.16                 about 1 Hz fall in 1 h, then more
    11:40-12:15    13      -16       +0.00 .. +0.07          0.041                flat, narrow
    14:20-15:20    21      -1        +0.10 .. +0.96          0.095                fall from +0.9 to +0.35 Hz in 10 min

Reading, in order of how much weight it can bear:
- The estimator's frequency error in injection tests is 0.003-0.008 Hz. The 02:06-02:42 swing (+0.06 to -0.18 and back to
  0 over 36 min, SNR -11 to +5 dB) and the 14:28-14:46 fall (+0.86 to +0.35 Hz, SNR -18 to +4 dB, spread narrowing from
  0.13 to 0.02-0.03 Hz) are far outside that and are smooth across consecutive slots. The first spots of the 14:28 group
  are below the +2 dB level where the spread estimate is unbiased, so the spread there is less certain than the shift.
- The 08:14-09:48 fall (about +0.7 to -1.7 Hz) rests on spots whose SNR fell from -4 to -22 dB and whose spread was
  0.12-0.31 Hz. After 09:34 the values are in the weak regime and several spots were gated bad. The deviation was back
  at +0.01 Hz at 11:16, after a 90-min gap with no decodes. Unconfirmed: a poor fit on weak, broadened signals or a real
  path effect are both possible.
- Between 11:44 and 12:46 the ok spots sit at +0.00 to +0.07 Hz with spread 0.02-0.07 Hz, so the nominal frequency and
  the Kiwi are consistent with each other to about 0.03 Hz when the path is calm. A constant offset of that size is not
  separable from a nominal-frequency error.
- Clock drift of the Kiwi is not ruled out: a common clock error would shift every signal equally, a path Doppler only
  this one. The cross-check against other stations in the same slots has not been done. The other frequent stations in
  this run have slot-to-slot frequency sigma of 0.2-2.3 Hz (unlocked transmitters), so only a subset can serve for it.
- One path, one receiver, one night. None of this is yet compared with an independent measurement.

TI4JWC (WSPRSonde, Costa Rica): 72 spots, 50 ok, at -14 to -29 dB; spread 0.04-0.30 Hz (median 0.146). Nominal frequency
unknown, so shift is not interpretable, and it was not heard at the Roth receiver.

Wanted next: (1) the clock cross-check against other stations in the same slots (existing JSON only); (2) comparison of
the 02:00-03:00, 08:00-10:00 and 14:20-15:20 UTC deviation series with the Boulder digisonde (GIRO) height and foF2
trends for the same hours; (3) a second night, ideally covering dusk, which this run missed.

Clock cross-check (Montana, same day): per-slot median frequency residual of the four stable other stations (KB5RG, N3AIU,
N5CSC, W6EXT; at least 15 ok spots each, small wander; residual = frequency minus the station's own median), 20-min bins,
against WW0WWV deviation. Only 2-9 spots per bin and the stations' own path Doppler is not removed, so this can exclude a
common clock drift above about 0.3-0.5 Hz, not below.
- 08:40-09:40 UTC: reference stays within about +-0.15 Hz while WW0WWV falls from +0.26 to -0.68 Hz. The 1.4 Hz fall is
  not a common-mode (clock) effect. (One bin at 08:20 shows the reference at +0.55 Hz, from 2 spots only.)
- 14:20-15:20 UTC: reference flat to higher (+0.1 to +0.4 Hz) while WW0WWV falls from +0.76 to +0.23 Hz; not mirrored.
- 02:00-02:40 UTC: the 0.24 Hz swing is inside the reference scatter (-0.10 to +0.02 Hz, s.e. up to 0.15); a common drift of
  0.1-0.2 Hz is not excluded.
Reading: the large swings are specific to the WW0WWV signal (path, or fits at weak SNR), not receiver clock. The small
ones remain open until compared with an independent measurement (GIRO digisonde).

## Comparison with a GIRO digisonde (Pt. Arguello, 2026-12-30)

Boulder (BC840) and Idaho National Lab (IF843) have no real-time data in GIRO (confirmed by the directory; both queries
returned "No measurement data"). The nearest station with real-time data is Pt. Arguello, CA (PA836, 34.8 N, 239.5 E),
about 1,400-1,500 km from both Fort Collins and the Montana receiver, so this is a coarse comparison of ionospheric state
and timing, not of the layer along the path. Data (local, gitignored like the Pruhonice files): `validation/data/ptarguello_foF2_20261230.txt` and
`ptarguello_hmF2_20261230.txt` (GIRO DIDBase `fastchar/getbest`, 00:00-14:15 UTC, about 7.5-min cadence, autoscaled;
CC-BY-NC-SA 4.0; credit the PA836 data provider and the Lowell GIRO Data Center).

    window (UTC)    foF2 (MHz)   hmF2 (km)           WW0WWV deviation (Hz)
    01:00-02:00     6.2 -> 4.8   254 -> 246          (02:06-02:42: +0.06 -> -0.18 -> 0)
    03:00-04:30     3.3 -> 2.3   noisy -> 334        weak
    05:00-08:30     2.5-3.0      297-331             (04:46-05:30: -0.09 .. +0.02)
    09:00-09:30     3.1          254-260             08:14-09:48: +0.7 -> -1.7
    10:30-11:30     3.1-3.3      317-323             11:44-12:46: +0.00 .. +0.07 (flat)
    13:00-14:00     3.5 -> 3.0   284 -> 226          14:28-14:46: +0.86 -> +0.35

Reading (qualitative; no fit done):
- 08:14-09:48: hmF2 falls from about 305 km (08:30) to 254 km (09:00) and rises again from 09:30 to 317 km (10:30). A
  falling layer shortens the path (positive shift), a rising one lengthens it (negative), the same sign sequence as the
  deviation. Order of magnitude: a layer moving 1.7 km/min over a 1,200 km path gives about 0.6 Hz at 7 MHz (1 Hz = 43 m/s
  of path rate), the same order as the observed fall. This assumes positive deviation means a shortening path and that the
  nominal frequency and Kiwi are right.
- 11:44-12:46: hmF2 steady at 297-323 km, matching the flat narrow state.
- 14:28-14:46: hmF2 falling before dawn (284 -> 253 -> 226 km at 13:00-14:00) matches the positive shift; the digisonde
  data end at about 14:15, so the WW0WWV fall itself is not covered.
- 02:06-02:42: hmF2 flat within noise; unresolved (foF2 shows the usual sunset decay).
- Limits: station 1,400-1,500 km away, autoscaled and noisy heights, hmF2 is the peak not the reflection height, one
  night. This supports layer motion as the cause of the large swings and does not validate them. Wanted: a nearer station
  with data, or a repeat night on a path that a digisonde sits under.

## Montana dusk (2026-12-30, 22:44-01:58 UTC): same-distance replication of the dusk narrowing

Capture: EurekaSDR #2, Montana (DN28), 40 m WSPR, run from the server laptop (Python env built on the server, `wsprd`
and `wsprcode` from the WSJT-X package; same code and config as the laptop runs, one start-up stall of two slots before
samples flowed, then none). 85 slots with IQ, 84 with decodes, 663 messages, 502 ok; 84 WW0WWV spots, 35 TI4JWC.
`aggregate.py --rx-grid DN28 --bin 60min`.

All-station median spread per hour (ok messages): 22:00 0.132 Hz (n=44), 23:00 0.146 (156), 00:00 0.150 (147), 01:00
0.114 (155). Two-ray fraction rises to 0.18 [0.12, 0.24] at 01:00 (0.05-0.07 before), with a weaker second ray (power
ratio 0.24 against 0.58-0.67). Station-demeaned spread vs time: Spearman -0.19. Spread vs reported SNR: 0.00.

Same-distance, SNR-matched check, early (22:00-24:00) vs late (01:00-02:00), ok messages with symbol SNR >= 2 dB:

    band          early (n, stn) med    late (n, stn) med     p msgs    p stn    shared (narrower late)  med snr_sym
    1000-2000     68, 20  0.153         63, 26  0.106         2.7e-5    0.010    11 (9)                  6.0 / 7.2
    2000-4000     48, 26  0.213         37, 27  0.126         2.7e-6    0.016    12 (10)                 6.9 / 6.7

Without the SNR cut: 1000-2000 km 0.142 -> 0.096 Hz (p = 1e-4), 2000-4000 km 0.179 -> 0.115 Hz (p = 1e-4). The 0-1000 km
bands have too few late messages to test (0-6 messages, 1-2 shared stations). WW0WWV alone: 30-min median spread
0.17-0.22 Hz from 22:30 to 01:30, 0.066 Hz in the 01:30-02:00 bin.

Reading: the spread is lower after dark than around sunset (Montana sunset about 23:30 UTC) at matched distance and
matched symbol SNR, with most shared stations narrower later. In the 1-2k km band the drop is 31% (Dec 21 at Roth: 44%,
0.102 -> 0.057 Hz). This is the second night, on a different receiver, continent and path mix, in which the dusk narrowing
survives both controls. Limits: one night at this receiver; the early window straddles sunset; no dusk-to-dawn null yet.

WW0WWV path shift in the same run (deviation of `rf_freq_hz` from 7040050.130 Hz, ok spots, SNR -20 to +4 dB): swings of
-0.7 to 0 Hz between 22:44 and 00:44, noisier and weaker 00:48-01:22 (one bad-quality spot at 00:48, +0.46 Hz), narrow
spread (0.03-0.05 Hz) at 01:24-01:36 and two-ray (0.07-0.11 Hz) at 01:40-01:56. Not yet compared with the digisonde.
