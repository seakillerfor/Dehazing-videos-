# Video Dehazing & Enhancement Suite

This project implements several **single-frame and video** enhancement/dehazing methods, plus an optional **Auto-Tune** module and built-in **quality metrics**. It targets the common assignment: *increase contrast and reveal details obscured by haze/fog*, using both **spatial-domain** and **frequency-domain** techniques.

Implemented methods:

- `dcp` — **Dark Channel Prior** with temporal EMA smoothing (video-friendly)
- `retinex_ssr` — **Single-Scale Retinex** (stable)
- `retinex_msrcr` — **Multi-Scale Retinex with Color Restoration** (stronger enhancement)
- `homo_spatial` — **Homomorphic filtering in the spatial domain** (on Y channel)
- `homo_freq` — **Homomorphic filtering in the frequency domain** (on HSV V)
- `clahe` — CLAHE on LAB L channel (baseline / control)

> The script processes **videos** (frame by frame). The same functions can be reused for still images if needed.

---

## Repository Layout

```
.
├── baseline.py            # Main entry (methods + metrics + optional Auto-Tune)
├── baseline_auto.py       # Variant / backup (your evolving version)
├── outputs_v2/            # Results (mp4, csv metrics, snapshot jpg)
├── train.mp4              # Example input (provide your own)
└── README.md
```

---

## Requirements

- Python ≥ 3.8 (3.13 works as well)
- `opencv-python`, `numpy`

```bash
pip install -U numpy opencv-python
# If you hit codec issues on Linux, try:
# pip install -U opencv-contrib-python
```

---

## Quick Start

### 1) Run 3 representative methods (recommended demo)

```bash
python baseline.py \
  --input ./train.mp4 \
  --methods dcp,retinex_ssr,homo_spatial \
  --out_dir outputs_v2 --prefix demo \
  --auto_tune 1 --auto_update_every 12 --auto_warmup 20 --auto_ema 0.65
```

### 2) Run only DCP (speed-oriented)

```bash
python baseline.py \
  --input ./train.mp4 \
  --methods dcp \
  --downscale 0.5 --dcp_win 15 --guide_r 30 --omega 0.95 --t0 0.05 \
  --ema_t 0.7 --ema_A 0.9
```

### 3) Run all methods (full comparison)

```bash
python baseline.py \
  --input ./train.mp4 \
  --methods dcp,retinex_ssr,retinex_msrcr,homo_spatial,homo_freq,clahe \
  --out_dir outputs_v2 --prefix full \
  --auto_tune 1
```

---

## Output Artifacts

After a run, the following files are created under `out_dir`:

- Per-method videos: `{prefix}_{method}.mp4`
- Metrics table (CSV): `{prefix}_metrics.csv`
- Side-by-side snapshot of the same frame: `{prefix}_snapshot_cmp.jpg`

### Metrics reported

- `fps_est` — estimated processing FPS (frames / total elapsed time)  
- `grad_energy_mean` — gradient energy; higher ≈ sharper / more details  
- `entropy_mean` — grayscale entropy; higher ≈ richer information  
- `colorfulness_mean` — colorfulness index (too high may look unnatural, too low looks gray)  
- `miv_flicker_std` — per-frame mean intensity variation (std of first differences); **lower = more stable**  

> **Fair speed comparison**: run **one method at a time**. Running many methods in one pass shares the same time budget and reduces `fps_est`.

---

## Method Notes (for reports)

- **Dark Channel Prior (DCP)**  
  Based on the atmospheric scattering model, local dark channel in hazy images tends to be near zero. We estimate transmission `t` and airlight `A`, then recover the haze-free image.  
  Video path adds **EMA smoothing** for `t` and `A` and an optional **downscale** path for speed.

- **Retinex (SSR / MSRCR)**  
  Use `log(I) = log(L) + log(R)` to separate illumination and reflectance. SSR uses a single Gaussian scale (more stable); MSRCR uses multiple scales + color restoration (stronger enhancement but can flicker), so temporal smoothing is recommended if used for video.

- **Homomorphic Filtering**  
  Same illumination/reflectance idea:
  - Spatial version works in Y (luma) with a log decomposition, then different gains for low/high frequencies.
  - Frequency version applies a Gaussian high-pass on HSV V in the Fourier domain—more “textbook” and usually **very stable** temporally.

- **CLAHE**  
  Local contrast enhancement on LAB L channel; good baseline/control.

---

## Key CLI Options

### General
- `--input` (required): path to the input video
- `--methods`: comma-separated list of methods
- `--out_dir`: output directory (default `outputs_v2`)
- `--prefix`: prefix for output files
- `--fourcc`: video codec (default `mp4v`; try `XVID` or `avc1` if needed)

### DCP
- `--dcp_win` (7–15): dark-channel window
- `--omega` (0.90–0.98): dehazing strength
- `--t0` (0.05–0.10): lower bound of transmission
- `--guide_r`, `--guide_eps`: guided-filter radius / regularization
- `--downscale` (0.4–0.6): speed/quality trade-off
- `--ema_t`, `--ema_A`: temporal EMA for `t` and `A` (video stabilization)

### Retinex
- `--retinex_sigma` (30–60): SSR Gaussian scale
- `--msr_sigmas` (e.g., 15 80 250): MSRCR multi-scales
- `--msr_gamma_global`, `--msr_gamma_local`, `--msr_blend`: MSRCR controls

### Homomorphic
- Spatial: `--homo_sigma`, `--homo_gamma_low`, `--homo_gamma_high`
- Frequency: `--homo_sigma_freq`, `--homo_alpha`, `--homo_beta`

### Auto-Tune (scene-aware, optional)
- `--auto_tune` **(0/1)**: enable adaptive tuning
- `--auto_update_every`: re-target parameters every N frames
- `--auto_warmup`: warm-up frames to build a stable baseline
- `--auto_ema`: EMA smoothing strength for tuned parameters
- `--auto_hist_bins`: histogram bins for scene correlation
- `--auto_scene_corr_th`: scene change if hist correlation < threshold
- `--auto_scene_delta_th`: scene change if mean abs gray delta > threshold
- `--auto_hysteresis`: minimal effective change to actually update a param
- `--auto_quant`: quantization step (suppresses tiny parameter jitter)
- `--auto_log_every`: print tuned parameters every K frames (0 = off)

**Design goals:** scene-aware re-estimation, percentile-based stats, hysteresis + quantization to remove flicker, EMA smoothing for stability. It only makes **visible changes when needed** (e.g., haze/illumination changes or shot changes), and stays quiet on steady scenes.

---

## Suggested Experiment Flow

1. **Method comparison:** run all methods once, inspect `{prefix}_metrics.csv` and the snapshot.  
2. **Speed comparison:** run each method **individually** and compare `fps_est`.  
3. **Temporal stability:** check `miv_flicker_std` and visually inspect transitions/cuts.  
4. **Auto-Tune benefit:** on videos with varying haze/illumination, compare `--auto_tune 1` vs `0`.

---

## Troubleshooting

- **Output video won’t play / audio-only:**  
  Try a different codec: `--fourcc XVID` or `--fourcc avc1`. On Linux, VLC/ffplay are robust players.

- **Runtime warnings around `power`/`log`:**  
  The implementation clamps small values and normalizes, but some warnings can still appear due to broadcasting. They generally do not affect output.

- **Low FPS:**  
  For fair results, run one method at a time. Increase `--downscale` for DCP, reduce `--guide_r`, disable Auto-Tune (`--auto_tune 0`), or increase `--auto_update_every`/`--auto_warmup`.

- **Too vivid or too gray:**  
  - MSRCR: adjust `--msr_blend`, `--msr_gamma_*`  
  - Homomorphic: tweak `--homo_gamma_low/high` or frequency `alpha/beta`

---

## Extending the Suite

1. Implement your function: `def my_method_bgr(frame_bgr, ...): return out_bgr`
2. Add a new branch in `process_video` under `for m in methods:`
3. Call it via `--methods my_method`

---

## References (core reading)

- Kaiming He, Jian Sun, Xiaoou Tang. **Single Image Haze Removal Using Dark Channel Prior.**  
- Jobson, Rahman, Woodell. **A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes.**  
- *Color Image Enhancement using Single-Scale Retinex based on an Improved Image Formation Model.*  
- *Real-Time Video Dehazing Based on Spatio-Temporal* (for video smoothing ideas).

> Add your course PDF references here if required by the assignment.

---

## Acknowledgments

- **Video team**: implementation & evaluation.  
- **Image team**: baselines and metrics references (e.g., NIQE for stills).  
- Classic papers and open ideas inspired parts of the implementation; this is a teaching/replication-friendly codebase.

---

*License:* add your preferred license (e.g., MIT) if you plan to release the code.
