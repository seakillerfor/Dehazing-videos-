#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, csv, time, math
import numpy as np
import cv2 as cv

# =============== Utils & I/O ===============
def im2float01(img_bgr):
    if img_bgr.dtype == np.uint8:
        return img_bgr.astype(np.float32) / 255.0
    return img_bgr.astype(np.float32)

def float01_to_u8(img):
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)

def ensure_dir(p): os.makedirs(p, exist_ok=True)

# =============== Metrics ===============
def grad_energy(frame_bgr):
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    return float((np.abs(gx) + np.abs(gy)).mean())

def entropy_metric(frame_bgr):
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    hist = cv.calcHist([gray],[0],None,[256],[0,256]).ravel()
    p = hist / (hist.sum() + 1e-8)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def colorfulness(frame_bgr):
    B, G, R = cv.split(frame_bgr.astype(np.float32))
    rg = np.abs(R - G)
    yb = np.abs(0.5*(R + G) - B)
    return float(np.sqrt(rg.var() + yb.var()) + 0.3*np.sqrt(rg.mean()**2 + yb.mean()**2))

# ---- NEW: RMS 对比度 ----
def rms_contrast(frame_bgr):
    """灰度标准差（灰度先归一化到[0,1]）"""
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(gray.std())

class MetricTracker:
    def __init__(self):
        self.n = 0
        self.grad, self.ent, self.col = [], [], []
        self.mean_intensity = []
        self.rms = []  # NEW

    def update(self, frame_bgr):
        self.n += 1
        self.grad.append(grad_energy(frame_bgr))
        self.ent.append(entropy_metric(frame_bgr))
        self.col.append(colorfulness(frame_bgr))
        self.mean_intensity.append(float(frame_bgr.mean()))
        self.rms.append(rms_contrast(frame_bgr))  # NEW

    def summarize(self, fps_est):
        flicker = float(np.std(np.diff(self.mean_intensity))) if len(self.mean_intensity) > 1 else np.nan
        return dict(
            frames=int(self.n),
            fps_est=float(fps_est),
            grad_energy_mean=float(np.mean(self.grad)) if self.grad else np.nan,
            entropy_mean=float(np.mean(self.ent)) if self.ent else np.nan,
            colorfulness_mean=float(np.mean(self.col)) if self.col else np.nan,
            miv_flicker_std=flicker,
            rms_contrast_mean=float(np.mean(self.rms)) if self.rms else np.nan  # NEW
        )

# =============== Guided Filter (true box-sum via integral) ===============
def _boxfilter_sum(src, r):
    """sum over (2r+1)^2 window using integral image (not normalized)."""
    h, w = src.shape
    integ = cv.integral(src)  # (h+1, w+1)
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    out = np.empty_like(src, dtype=np.float32)
    for i in range(h):
        top, bottom = y0[i], y1[i]
        row_sum = (integ[bottom, x1] - integ[top, x1] - integ[bottom, x0] + integ[top, x0])
        out[i, :] = row_sum
    return out

def guided_filter(I, p, r=40, eps=1e-3):
    I = I.astype(np.float32); p = p.astype(np.float32)
    ones = np.ones_like(I, dtype=np.float32)
    N = _boxfilter_sum(ones, r)
    mean_I = _boxfilter_sum(I, r) / (N + 1e-8)
    mean_p = _boxfilter_sum(p, r) / (N + 1e-8)
    mean_Ip = _boxfilter_sum(I*p, r) / (N + 1e-8)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = _boxfilter_sum(I*I, r) / (N + 1e-8)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = _boxfilter_sum(a, r) / (N + 1e-8)
    mean_b = _boxfilter_sum(b, r) / (N + 1e-8)
    q = mean_a * I + mean_b
    return q

# =============== DCP (normalized + EMA + downscale) ===============
def dark_channel(img01, win=15):
    return cv.erode(np.min(img01, axis=2), cv.getStructuringElement(cv.MORPH_RECT, (win, win)))

def estimate_A(img01, dark, top_percent=0.001):
    h, w = dark.shape
    n = max(1, int(h*w*top_percent))
    flat_idx = np.argpartition(dark.reshape(-1), -n)[-n:]
    cand = img01.reshape(-1,3)[flat_idx]
    sums = cand.sum(axis=1)
    return cand[np.argmax(sums)]  # in [0,1], shape (3,)

def estimate_transmission(img01, A, win=15, omega=0.95):
    normed = img01 / (A.reshape(1,1,3) + 1e-8)
    t = 1.0 - omega * cv.erode(np.min(normed, axis=2), cv.getStructuringElement(cv.MORPH_RECT, (win, win)))
    return np.clip(t, 0.05, 1.0)

def recover_J(img01, t, A, t0=0.05):
    t = np.maximum(t, t0)[:, :, None]
    J = (img01 - A) / t + A
    return np.clip(J, 0.0, 1.0)

class TemporalEMA:
    def __init__(self, alpha_t=0.7, alpha_A=0.9):
        self.alpha_t = float(alpha_t); self.alpha_A = float(alpha_A)
        self.t_prev = None; self.A_prev = None
    def smooth(self, t, A):
        if self.t_prev is None: self.t_prev = t
        else: self.t_prev = self.alpha_t * self.t_prev + (1 - self.alpha_t) * t
        if self.A_prev is None: self.A_prev = A
        else: self.A_prev = self.alpha_A * self.A_prev + (1 - self.alpha_A) * A
        return self.t_prev, self.A_prev

def dcp_enhance_bgr(frame_bgr, state: TemporalEMA,
                    dcp_win=15, omega=0.95, t0=0.05,
                    guide_r=30, guide_eps=1e-3,
                    downscale=0.5):
    img01 = im2float01(frame_bgr)
    H, W = img01.shape[:2]
    small = cv.resize(img01, (0,0), fx=downscale, fy=downscale, interpolation=cv.INTER_AREA) if downscale!=1.0 else img01
    dc = dark_channel(small, win=dcp_win)
    A = estimate_A(small, dc, top_percent=0.001)
    t_raw = estimate_transmission(small, A, win=dcp_win, omega=omega)
    guide = cv.cvtColor(float01_to_u8(small), cv.COLOR_BGR2GRAY).astype(np.float32)/255.0
    t_ref_small = guided_filter(guide, t_raw.astype(np.float32), r=guide_r, eps=guide_eps)
    t_ref = cv.resize(t_ref_small, (W, H), interpolation=cv.INTER_LINEAR)
    # EMA for video stability
    t_s, A_s = state.smooth(t_ref, A)
    J = recover_J(img01, t_s, A_s, t0=t0)
    return float01_to_u8(J)

# =============== Retinex ===============
def retinex_ssr_bgr(frame_bgr, sigma=40):
    """稳态：单尺度 SSR, 只改 HSV.V"""
    hsv = cv.cvtColor(frame_bgr, cv.COLOR_BGR2HSV).astype(np.float32)
    V = hsv[:,:,2] / 255.0
    blur = cv.GaussianBlur(V, (0,0), sigmaX=sigma, sigmaY=sigma)
    blur = np.clip(blur, 1e-6, 1.0)
    R = np.log(V + 1e-6) - np.log(blur)
    R -= R.min(); R /= (R.max() + 1e-6)
    hsv[:,:,2] = np.clip(R * 255.0, 0, 255)
    return cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)

def retinex_msrcr_bgr(frame_bgr, sigmas=(15,80,250), gamma_global=0.8, gamma_local=0.4, blend=0.5):
    """更强：MSRCR-like on HSV.V（增强版：对归一化/幂运算做了数值保护）"""
    hsv = cv.cvtColor(frame_bgr, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)

    # 1) 准备浮点与偏移（避免 log(0)）
    v_f = v.astype(np.float32) + 1.0  # [1, 256]

    # 2) 多尺度 Retinex
    ret = np.zeros_like(v_f, dtype=np.float32)
    for sgm in sigmas:
        blur = cv.GaussianBlur(v_f, (0,0), sgm)
        ret += np.log(v_f) - np.log(blur + 1e-6)
    ret /= float(len(sigmas))

    # 3) 安全归一化到 [0,255]
    r_min = float(ret.min())
    r_max = float(ret.max())
    if r_max - r_min < 1e-6:
        ret[:] = 0.0
    else:
        ret = (ret - r_min) * (255.0 / (r_max - r_min))
    ret = np.clip(ret, 0.0, 255.0)

    # 4) 全局分量：用安全的 min-max 归一化 + 幂
    v32 = v.astype(np.float32)
    v_min = float(v32.min())
    v_max = float(v32.max())
    if v_max - v_min < 1e-6:
        v_glob = np.zeros_like(v32)
    else:
        v_glob = (v32 - v_min) * (255.0 / (v_max - v_min))
    # clip + 去除 NaN/Inf
    base = np.clip(v_glob, 0.0, 255.0) / 255.0
    base = np.nan_to_num(base, nan=0.0, posinf=1.0, neginf=0.0)
    gamma_global = max(float(gamma_global), 1e-6)
    v_glob = (base ** gamma_global) * 255.0

    # 5) 融合 & 局部 gamma
    v_out = blend * ret + (1.0 - blend) * v_glob
    base2 = np.clip(v_out, 0.0, 255.0) / 255.0
    base2 = np.nan_to_num(base2, nan=0.0, posinf=1.0, neginf=0.0)
    gamma_local = max(float(gamma_local), 1e-6)
    v_out = (base2 ** gamma_local) * 255.0
    v_out = np.clip(v_out, 0.0, 255.0).astype(np.uint8)

    return cv.cvtColor(cv.merge([h, s, v_out]), cv.COLOR_HSV2BGR)

# =============== Homomorphic ===============
def homomorphic_spatial_bgr(frame_bgr, sigma=30, gamma_low=0.7, gamma_high=1.5):
    """空间域：在 Y 通道做 log 分解，更快、易调参"""
    ycrcb = cv.cvtColor(frame_bgr, cv.COLOR_BGR2YCrCb).astype(np.float32)
    Y = ycrcb[:,:,0] / 255.0
    Y = np.clip(Y, 1e-6, 1.0)
    L = cv.GaussianBlur(np.log(Y), (0,0), sigmaX=sigma, sigmaY=sigma) # illumination
    R = np.log(Y) - L                                                 # reflectance
    out_log = gamma_low * L + gamma_high * R
    outY = np.exp(out_log)
    outY = (outY - outY.min()) / (outY.max() - outY.min() + 1e-6)
    ycrcb[:,:,0] = outY * 255.0
    return cv.cvtColor(ycrcb.astype(np.uint8), cv.COLOR_YCrCb2BGR)

def homomorphic_freq_bgr(frame_bgr, sigma=10.0, alpha=0.7, beta=1.5):
    """频域:HSV.V 上的高斯高通，教科书型"""
    hsv = cv.cvtColor(frame_bgr, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)
    v32 = v.astype(np.float32) + 1.0
    log_v = np.log(v32)
    rows, cols = v.shape
    crow, ccol = rows//2, cols//2
    u = np.arange(rows, dtype=np.float32) - crow
    vvv = np.arange(cols, dtype=np.float32) - ccol
    V, U = np.meshgrid(vvv, u)
    D2 = U*U + V*V
    H = 1.0 - np.exp(-D2/(2*sigma*sigma))  # 高通
    H = alpha + beta * H                   # 低频保留alpha, 高频提升beta
    F = np.fft.fft2(log_v)
    Fshift = np.fft.fftshift(F)
    Gshift = H * Fshift
    G = np.fft.ifftshift(Gshift)
    g = np.fft.ifft2(G)
    out_v = np.exp(np.real(g))
    out_v = np.clip(out_v, 0, 255).astype(np.uint8)
    return cv.cvtColor(cv.merge([h, s, out_v]), cv.COLOR_HSV2BGR)

# =============== CLAHE (baseline) ===============
def clahe_bgr(frame_bgr, clip=2.0, tile=8):
    lab = cv.cvtColor(frame_bgr, cv.COLOR_BGR2LAB)
    L, A, B = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=clip, tileGridSize=(tile,tile))
    L2 = clahe.apply(L)
    return cv.cvtColor(cv.merge([L2,A,B]), cv.COLOR_LAB2BGR)

# =============== Auto Tuning (Adaptive Parameters) ===============
def _frame_stats(frame_bgr, dcp_win_for_stats=15):
    """提取基础统计：亮度均值/对比度（灰度std）/暗通道均值（雾浓度 proxy）"""
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    mean_brightness = float(gray.mean()) / 255.0
    contrast = float(gray.std()) / 255.0
    img01 = im2float01(frame_bgr)
    dark = dark_channel(img01, win=dcp_win_for_stats)  # [0,1]
    fog_level = float(dark.mean())                     # 暗通道越亮→雾越浓
    return dict(mean_brightness=mean_brightness,
                contrast=contrast,
                fog_level=fog_level)

def _ema(prev, new, alpha):
    return new if prev is None else (alpha * prev + (1 - alpha) * new)

class AutoTuner:
    """
    依据帧统计量自适应更新各方法的关键参数，并做轻度 EMA 平滑避免抖动。
    用法：
        tuner = AutoTuner(update_every=10, ema=0.6)
        tuner.update(stats)
        p = tuner.for_dcp(base_args)
    """
    def __init__(self, update_every=10, ema=0.6):
        self.update_every = max(1, int(update_every))
        self.ema = float(ema)
        self.count = 0
        self.stats = None
        # 平滑存储
        self.dcp_params = {}
        self.retinex_ssr_params = {}
        self.retinex_msrcr_params = {}
        self.homo_spatial_params = {}
        self.homo_freq_params = {}

    def _smooth_clip(self, store_dict, key, val, lo, hi):
        v = _ema(store_dict.get(key), float(np.clip(val, lo, hi)), self.ema)
        store_dict[key] = float(np.clip(v, lo, hi))

    def update(self, stats):
        """每帧都可以调用；每 update_every 帧刷新一次目标值，其余时间使用EMA平滑"""
        self.count += 1
        if self.stats is None:
            self.stats = stats
        if (self.count % self.update_every) == 0:
            self.stats = stats

    # ----------------- 各方法自适应规则 -----------------
    def for_dcp(self, base):
        s = self.stats or dict(mean_brightness=0.5, contrast=0.2, fog_level=0.5)
        mb, ct, fog = s["mean_brightness"], s["contrast"], s["fog_level"]
        omega = 0.90 + 0.08 * fog
        t0 = 0.08 - 0.06 * (mb - 0.5)
        downscale = 0.4 + 0.2 * (0.5 + 0.5 * fog)  # 0.4~0.6
        guide_r = int(np.clip((base.guide_r if hasattr(base, "guide_r") else 30) * (0.9 + 0.4 * fog), 15, 60))
        self._smooth_clip(self.dcp_params, "omega", omega, 0.90, 0.98)
        self._smooth_clip(self.dcp_params, "t0",    t0,    0.05, 0.10)
        self._smooth_clip(self.dcp_params, "downscale", downscale, 0.4, 0.6)
        self.dcp_params["guide_r"] = guide_r
        return dict(
            dcp_win = getattr(base, "dcp_win", 15),
            omega   = self.dcp_params["omega"],
            t0      = self.dcp_params["t0"],
            guide_r = self.dcp_params["guide_r"],
            guide_eps = getattr(base, "guide_eps", 1e-3),
            downscale = self.dcp_params["downscale"]
        )

    def for_retinex_ssr(self, base):
        s = self.stats or dict(mean_brightness=0.5, contrast=0.2, fog_level=0.5)
        ct = s["contrast"]
        sigma = 60 - 40 * (ct / 0.3)   # ct≈0.3 时 sigma≈20；ct≈0 时 sigma≈60
        self._smooth_clip(self.retinex_ssr_params, "sigma", sigma, 30, 60)
        return dict(sigma=self.retinex_ssr_params["sigma"])

    def for_retinex_msrcr(self, base):
        s = self.stats or dict(mean_brightness=0.5, contrast=0.2, fog_level=0.5)
        mb, ct = s["mean_brightness"], s["contrast"]
        gamma_global = 1.0 - (mb - 0.5) * 0.6
        blend = 0.6 - 0.3 * (ct / 0.3)
        gamma_local = getattr(base, "msr_gamma_local", 0.4)
        self._smooth_clip(self.retinex_msrcr_params, "gamma_global", gamma_global, 0.6, 1.0)
        self._smooth_clip(self.retinex_msrcr_params, "blend",        blend,        0.3, 0.7)
        return dict(
            sigmas = tuple(getattr(base, "msr_sigmas", (15,80,250))),
            gamma_global = self.retinex_msrcr_params["gamma_global"],
            gamma_local  = gamma_local,
            blend        = self.retinex_msrcr_params["blend"]
        )

    def for_homo_spatial(self, base):
        s = self.stats or dict(mean_brightness=0.5, contrast=0.2, fog_level=0.5)
        mb, ct = s["mean_brightness"], s["contrast"]
        gamma_low  = 0.8 - (mb - 0.5) * 0.4
        gamma_high = 1.3 + 0.5 * (0.2 - ct)
        sigma = getattr(base, "homo_sigma", 30.0)
        self._smooth_clip(self.homo_spatial_params, "gamma_low",  gamma_low,  0.6, 0.8)
        self._smooth_clip(self.homo_spatial_params, "gamma_high", gamma_high, 1.3, 1.6)
        return dict(
            sigma = sigma,
            gamma_low  = self.homo_spatial_params["gamma_low"],
            gamma_high = self.homo_spatial_params["gamma_high"]
        )

    def for_homo_freq(self, base):
        s = self.stats or dict(mean_brightness=0.5, contrast=0.2, fog_level=0.5)
        mb, ct = s["mean_brightness"], s["contrast"]
        alpha = 0.8 - (mb - 0.5) * 0.4
        beta  = 1.3 + 0.5 * (0.2 - ct)
        sigma = getattr(base, "homo_sigma_freq", 10.0)
        self._smooth_clip(self.homo_freq_params, "alpha", alpha, 0.6, 0.8)
        self._smooth_clip(self.homo_freq_params, "beta",  beta,  1.3, 1.6)
        return dict(
            sigma = sigma,
            alpha = self.homo_freq_params["alpha"],
            beta  = self.homo_freq_params["beta"]
        )

# =============== Processing Loop ===============
def process_video(args):
    cap = cv.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")
    W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS) or 25.0

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    ensure_dir(args.out_dir)
    fourcc = cv.VideoWriter_fourcc(*args.fourcc)
    writers, trackers, states = {}, {}, {}
    for m in methods:
        path = os.path.join(args.out_dir, f"{args.prefix}_{m}.mp4")
        writers[m] = cv.VideoWriter(path, fourcc, fps, (W, H))
        trackers[m] = MetricTracker()
        if m == "dcp":
            states[m] = TemporalEMA(alpha_t=args.ema_t, alpha_A=args.ema_A)

    # Auto tuner（在读帧前创建）
    tuner = AutoTuner(update_every=getattr(args, "auto_update_every", 10),
                      ema=getattr(args, "auto_ema", 0.6)) if getattr(args, "auto_tune", False) else None

    snap_idx = max(0, int(args.snapshot_sec * fps))
    snapshot_saved = False
    snapshots = {}

    frames = 0
    t0 = {m: time.time() for m in methods}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        # 先更新自适应统计
        if tuner is not None:
            stats = _frame_stats(frame)
            tuner.update(stats)

        for m in methods:
            if m == "dcp":
                if tuner is not None:
                    tp = tuner.for_dcp(args)
                    out = dcp_enhance_bgr(frame, states[m],
                                          dcp_win=tp["dcp_win"], omega=tp["omega"], t0=tp["t0"],
                                          guide_r=tp["guide_r"], guide_eps=args.guide_eps,
                                          downscale=tp["downscale"])
                else:
                    out = dcp_enhance_bgr(frame, states[m],
                                          dcp_win=args.dcp_win, omega=args.omega, t0=args.t0,
                                          guide_r=args.guide_r, guide_eps=args.guide_eps,
                                          downscale=args.downscale)

            elif m == "retinex_ssr":
                if tuner is not None:
                    tp = tuner.for_retinex_ssr(args)
                    out = retinex_ssr_bgr(frame, sigma=tp["sigma"])
                else:
                    out = retinex_ssr_bgr(frame, sigma=args.retinex_sigma)

            elif m == "retinex_msrcr":
                if tuner is not None:
                    tp = tuner.for_retinex_msrcr(args)
                    out = retinex_msrcr_bgr(frame,
                                            sigmas=tp["sigmas"],
                                            gamma_global=tp["gamma_global"],
                                            gamma_local=tp["gamma_local"],
                                            blend=tp["blend"])
                else:
                    out = retinex_msrcr_bgr(frame,
                                            sigmas=tuple(args.msr_sigmas),
                                            gamma_global=args.msr_gamma_global,
                                            gamma_local=args.msr_gamma_local,
                                            blend=args.msr_blend)

            elif m == "homo_spatial":
                if tuner is not None:
                    tp = tuner.for_homo_spatial(args)
                    out = homomorphic_spatial_bgr(frame,
                                                  sigma=tp["sigma"],
                                                  gamma_low=tp["gamma_low"],
                                                  gamma_high=tp["gamma_high"])
                else:
                    out = homomorphic_spatial_bgr(frame,
                                                  sigma=args.homo_sigma,
                                                  gamma_low=args.homo_gamma_low,
                                                  gamma_high=args.homo_gamma_high)

            elif m == "homo_freq":
                if tuner is not None:
                    tp = tuner.for_homo_freq(args)
                    out = homomorphic_freq_bgr(frame,
                                               sigma=tp["sigma"],
                                               alpha=tp["alpha"],
                                               beta=tp["beta"])
                else:
                    out = homomorphic_freq_bgr(frame,
                                               sigma=args.homo_sigma_freq,
                                               alpha=args.homo_alpha,
                                               beta=args.homo_beta)

            elif m == "clahe":
                out = clahe_bgr(frame, clip=args.clahe_clip, tile=args.clahe_tile)

            else:
                raise ValueError(f"Unknown method: {m}")

            writers[m].write(out)
            trackers[m].update(out)
            if (not snapshot_saved) and frames == snap_idx:
                snapshots[m] = out.copy()

        if (not snapshot_saved) and frames == snap_idx:
            snapshots["input"] = frame.copy()
            snapshot_saved = True

    cap.release()
    for w in writers.values():
        w.release()

    # Summaries
    results = []
    for m in methods:
        dt = time.time() - t0[m]
        fps_est = frames / dt if dt > 0 else 0.0
        s = trackers[m].summarize(fps_est); s["method"] = m
        results.append(s)

    # CSV（加入 RMS 列）
    csv_path = os.path.join(args.out_dir, f"{args.prefix}_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method","frames","fps_est","grad_energy_mean","entropy_mean",
            "colorfulness_mean","miv_flicker_std","rms_contrast_mean"  # NEW
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # snapshot comparison
    if snapshot_saved and snapshots:
        tiles = [snapshots["input"]] + [snapshots[m] for m in methods if m in snapshots]
        h = min(t.shape[0] for t in tiles)
        tiles = [cv.resize(t, (int(t.shape[1]*h/t.shape[0]), h)) for t in tiles]
        comp = np.concatenate(tiles, axis=1)
        cv.imwrite(os.path.join(args.out_dir, f"{args.prefix}_snapshot_cmp.jpg"), comp)

    print(f"[Done] Frames: {frames}")
    print(f"[CSV] {csv_path}")
    for m in methods:
        print(f"[OUT] {os.path.join(args.out_dir, f'{args.prefix}_{m}.mp4')}")
    if snapshot_saved:
        print(f"[IMG] {os.path.join(args.out_dir, f'{args.prefix}_snapshot_cmp.jpg')}")

# =============== CLI ===============
def build_argparser():
    p = argparse.ArgumentParser("Video Dehazing Suite (DCP + Retinex + Homomorphic + Metrics)")

    p.add_argument("--input", required=True)
    p.add_argument("--out_dir", default="outputs_v2")
    p.add_argument("--prefix", default="run")
    p.add_argument("--fourcc", default="mp4v")
    p.add_argument("--methods", default="dcp,retinex_ssr,homo_spatial",
                   help="comma list: dcp,retinex_ssr,retinex_msrcr,homo_spatial,homo_freq,clahe")

    # DCP
    p.add_argument("--dcp_win", type=int, default=15)
    p.add_argument("--omega", type=float, default=0.95)
    p.add_argument("--t0", type=float, default=0.05)
    p.add_argument("--guide_r", type=int, default=30)
    p.add_argument("--guide_eps", type=float, default=1e-3)
    p.add_argument("--downscale", type=float, default=0.5)
    p.add_argument("--ema_t", type=float, default=0.7)
    p.add_argument("--ema_A", type=float, default=0.9)

    # Retinex
    p.add_argument("--retinex_sigma", type=float, default=40.0)  # SSR
    p.add_argument("--msr_sigmas", type=float, nargs="+", default=[15,80,250])  # MSRCR
    p.add_argument("--msr_gamma_global", type=float, default=0.8)
    p.add_argument("--msr_gamma_local", type=float, default=0.4)
    p.add_argument("--msr_blend", type=float, default=0.5)

    # Homomorphic (spatial)
    p.add_argument("--homo_sigma", type=float, default=30.0)
    p.add_argument("--homo_gamma_low", type=float, default=0.7)
    p.add_argument("--homo_gamma_high", type=float, default=1.5)

    # Homomorphic (freq)
    p.add_argument("--homo_sigma_freq", type=float, default=10.0)
    p.add_argument("--homo_alpha", type=float, default=0.7)
    p.add_argument("--homo_beta", type=float, default=1.5)

    # CLAHE
    p.add_argument("--clahe_clip", type=float, default=2.0)
    p.add_argument("--clahe_tile", type=int, default=8)

    # Metrics control
    p.add_argument("--snapshot_sec", type=float, default=1.0)

    # Auto tune
    p.add_argument("--auto_tune", type=int, default=0, help="1 to enable adaptive parameter tuning")
    p.add_argument("--auto_update_every", type=int, default=10, help="update target params every N frames")
    p.add_argument("--auto_ema", type=float, default=0.6, help="EMA factor for smoothing tuned params")

    return p

def main():
    args = build_argparser().parse_args()
    ensure_dir(args.out_dir)
    process_video(args)

if __name__ == "__main__":
    main()