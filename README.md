# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nabila12667/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nabila12667/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): classify a vibration amplitude series as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimate the onset time of any change.

`main.py` (Python 3.13 standard library only) reads one JSON line per `.in` file (`timestamps`, `values`), drops low floor readings logged during inactive periods, ignores isolated sensor glitches, applies the insufficient-data rules (fewer than 15 active readings, active span under 14 days, or an unconfirmable departure only at the very end), then distinguishes a sustained rise from a step by whether the level is still climbing at the end, and a spike by elevation followed by recovery toward the baseline. Onsets are estimated by fitting the rising limb and extrapolating it back to the baseline, with a confirmed-departure fallback.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `name.in` in the input directory produces a `name.out` with one JSON line: `{"label": ..., "onset_time": ...}` (`onset_time` is `null` unless the label is a change).
