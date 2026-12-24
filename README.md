# Encrypted IoT Device Fingerprinting

Identifying smart-home devices from the timing of their network traffic alone, without reading packet contents, and
trying to flag devices the model has never seen.

The pipeline takes per-device packet captures, keeps only timestamps, packet sizes and direction, turns the gaps
between packets into fixed-size windows, and extracts wavelet (DWT) and plain statistical features from them. A
Random Forest names the device, and a variational autoencoder (VAE) trained on known devices decides whether a window
looks like a known device at all. Windows the VAE rejects are blocked. The rest are passed to the classifier.

**Status:** Phase 1 (offline pipeline and evaluation) is complete. Phase 2 (timing jitter, more devices, a live
dashboard) has not been started.

There's a longer write-up, with figures, on [my website](https://yashlohiya11.github.io/work/iot-fingerprinting/).

## Results (Phase 1, held-out test split)

| | Accuracy | Macro F1 |
|---|---:|---:|
| Random Forest on raw statistical features | 99.3% | 0.994 |
| Random Forest on DWT features | 93.4% | 0.940 |

Open-set check with the VAE (latent size 16, threshold at the 99th percentile of known-device validation error):

- 0.9% of known-device test windows were wrongly flagged as unknown.
- With BelkinWemoMotionSensor held out as the "unknown" device, only 3.2% of its windows were flagged. Its traffic
  timing is too close to the known devices for the VAE to separate. Raw statistical features raised that to 14.3%,
  which is still far too low.
- TPLinkSmartPlug was flagged every time in the comparison runs, so the final engine treats it as the unseen device.
  It is the easy case: 128 packets typically take it about an hour, against two to three and a half minutes for the
  other four.
- So the detector caught one of the two devices it was tested on.

Final routing (Step 9): 10 of 1,058 known-device test windows were blocked, and accuracy on the known set was 94.0%
overall and 94.2% on the windows the VAE let through.

Raw statistics beat DWT on this clean traffic. DWT was kept because the plan was to test it under timing jitter in
Phase 2, where it hasn't been measured yet. The numbers above come from the JSON files in `results/`, except the
14.3%, which `src/vae_compare.py` prints.

## Data

Five devices from [UNSW-IoTraffic](https://doi.org/10.5061/dryad.w0vt4b94b), a public dataset by UNSW Sydney:
AmazonEcho, BelkinWemoMotionSensor, PhilipsHue, SamsungCamera and TPLinkSmartPlug. It holds one pcap capture per
device, recorded between September 2016 and April 2017. The window used here is 22 to 24 November 2016, picked by
profiling daily packet counts so that all five devices were active at the same time.

| Device | Packets in window | Windows of 128 |
|---|---:|---:|
| BelkinWemoMotionSensor | 376,601 | 2,942 |
| PhilipsHue | 229,885 | 1,795 |
| SamsungCamera | 183,539 | 1,433 |
| AmazonEcho | 175,410 | 1,370 |
| TPLinkSmartPlug | 8,544 | 66 |
| **Total** | **973,979** | **7,606** |

NestProtectSmokeAlarm was dropped. 95% of its 702,949 packets fall on a single day (2 March 2017) and every other day
has only a few hundred packets, which is not enough for even a handful of windows.

The raw pcap files are not in the repository (`data/raw/` is git-ignored). The processed CSVs, feature files,
scalers, split assignments and trained models are included.

## Pipeline

Each step is a script under `src/` that reads `configs/phase1_config.yaml` and writes its output to `data/` or a
timestamped folder in `results/`.

| Step | Script | What it does |
|---|---|---|
| 1 | `notebooks/step1_explore.py`, `step1b_density_profile.py` | Read-only exploration and daily packet-density profiling |
| 2 | `src/preprocessing.py` | Parses pcapng with dpkt, keeps timestamp, size and direction, drops MAC and IP addresses |
| 3 | `src/iat.py` | Computes inter-arrival times per device |
| 4 | `src/windowing.py` | Applies `log(1 + IAT)`, cuts non-overlapping 128-packet windows, tags each with a 1-hour time block |
| 5 | `src/features_dwt.py` | 20 DWT features (db4, level 3) and 13 raw statistical features per window |
| 6 | `src/splits.py` | 70/15/15 split by time block with an automatic overlap check, scaler fit on train only |
| 7 | `src/classifier.py` | Random Forest on DWT and raw features, side-by-side comparison |
| 8 | `src/vae.py`, `vae_sweep.py`, `vae_compare.py` | VAE anomaly scoring, latent-size sweep (2 to 16), DWT vs raw comparison |
| 9 | `src/pipeline.py` | Final engine: VAE blocks or verifies, classifier labels what's verified |

## Design decisions

- **No identifiers in the features.** MAC and IP addresses are used only to decide packet direction and are never
  written out. The device label comes from the file name.
- **Leakage-safe splits.** Windows are split by contiguous 1-hour time blocks, not shuffled, and a check confirms that
  no block appears in more than one split. Scalers are fit on the training split only.
- **`log(1 + IAT)` instead of percentile clipping.** A clip threshold computed before splitting would leak test data
  into preprocessing. A fixed log transform has no learned parameters and still squeezes gaps from microseconds to
  minutes into a usable range, without throwing away real long idle periods.
- **Non-overlapping windows, incomplete windows dropped.** Each window is an independent slice of traffic, and no
  zero padding means no artificial edges for the wavelet transform to pick up.
- **Test split touched once.** Model choices are tuned on validation only.

## Running it

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
```

To rebuild from scratch, put the device pcap files in `data/raw/` (file names are listed in
`src/preprocessing.py`) and run the steps in order:

```bash
python src/preprocessing.py
python src/iat.py
python src/windowing.py
python src/features_dwt.py
python src/splits.py
python src/classifier.py
python src/vae.py
python src/pipeline.py
```

Steps 5 onward also run on the feature files already in `data/features/`.

To view the Phase 1 results as a report:

```bash
streamlit run phase1_report_app.py
```

## Tech

Python, NumPy, pandas, SciPy, PyWavelets, scikit-learn, PyTorch, dpkt, Streamlit, Plotly.

---

Built by [Yash Lohiya](https://yashlohiya11.github.io).
