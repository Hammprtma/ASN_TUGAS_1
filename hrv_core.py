"""
hrv_core.py — Pipeline Analisis Heart Rate Variability (HRV) Manual (Pure NumPy & Pandas).

Diadaptasi langsung dari notebook FP ASN KELOMPOK 1.ipynb:
1. Bandpass filter manual berbasis FFT (rfft / irfft)
2. Deteksi puncak adaptif (rolling mean + k * rolling std, refractory period)
3. Koreksi RR -> NN interval (batas fisiologis & deviasi median lokal)
4. Ekstraksi 24 fitur HRV (13 Time Domain, 8 Frequency Domain via Welch PSD manual, 3 Non-Linear)
5. Utilitas loader CSV & generator PPG sintetis (4 profil otonom) untuk mode demo
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


# =====================================================================
# 1. PRE-PROCESSING & DETEKSI PUNCAK (PURE NUMPY / PANDAS)
# =====================================================================
def bandpass_fft(
    signal: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 5.0,
) -> np.ndarray:
    """Bandpass filter manual menggunakan FFT (Pure NumPy)."""
    sig = np.asarray(signal, dtype=float)
    n = len(sig)
    if n < 4:
        return sig.copy()

    sig_zero = sig - np.mean(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_vals = np.fft.rfft(sig_zero)

    nyq = fs / 2.0
    high = min(highcut, nyq * 0.95)
    mask = (freqs >= lowcut) & (freqs <= high)
    return np.fft.irfft(fft_vals * mask, n=n)


def detect_peaks_adaptive(
    signal: np.ndarray,
    fs: float = 50.0,
    lowcut: float = 0.5,
    highcut: float = 5.0,
    min_dist_sec: float = 0.35,
    thresh_k: float = 0.35,
    win_sec: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pre-processing & Deteksi Puncak Adaptif (Pure NumPy/Pandas):
    1. Bandpass filter (menghilangkan baseline wander & noise frekuensi tinggi)
    2. Threshold adaptif berbasis rolling mean + thresh_k * rolling std (window 2 detik)
    3. Deteksi local maxima dengan refractory period
    """
    sig_clean = bandpass_fft(signal, fs, lowcut=lowcut, highcut=highcut)

    win = max(5, int(round(win_sec * fs)))
    s = pd.Series(sig_clean)
    roll_mean = s.rolling(window=win, center=True, min_periods=1).mean().values
    roll_std = s.rolling(window=win, center=True, min_periods=1).std().fillna(0.0).values
    threshold = roll_mean + thresh_k * roll_std

    min_dist = max(1, int(round(min_dist_sec * fs)))
    peaks: list[int] = []
    for i in range(1, len(sig_clean) - 1):
        if (
            sig_clean[i] > threshold[i]
            and sig_clean[i] >= sig_clean[i - 1]
            and sig_clean[i] > sig_clean[i + 1]
        ):
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif sig_clean[i] > sig_clean[peaks[-1]]:
                peaks[-1] = i

    return np.array(peaks, dtype=int), sig_clean


def rr_to_nn(
    peaks: np.ndarray,
    fs: float = 50.0,
    min_rr: float = 300.0,
    max_rr: float = 2000.0,
    dev_thresh: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Konversi indeks puncak ke RR interval (ms), lalu bersihkan artefak menjadi NN interval:
    - Filter batas fisiologis: 300 ms (200 bpm) s/d 2000 ms (30 bpm)
    - Filter deviasi lokal: buang jika menyimpang > dev_thresh dari median lokal (11 beat)
    """
    if len(peaks) < 2:
        empty = np.array([], dtype=float)
        return empty, empty, empty, np.array([], dtype=bool)

    rr_ms = np.diff(peaks) / fs * 1000.0
    rr_times = peaks[1:] / fs

    valid_phys = (rr_ms >= min_rr) & (rr_ms <= max_rr)
    local_med = (
        pd.Series(rr_ms).rolling(window=11, center=True, min_periods=1).median().values
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        valid_local = np.abs(rr_ms - local_med) / local_med <= dev_thresh

    valid_mask = valid_phys & valid_local
    return rr_ms, rr_ms[valid_mask], rr_times[valid_mask], valid_mask


# =====================================================================
# 2. GEOMETRIC FEATURES (HTI & TINN) DAN WELCH PSD MANUAL
# =====================================================================
def compute_tinn_and_hti(
    nn_ms: np.ndarray,
    fs: float = 50.0,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Menghitung HTI dan TINN secara manual dari histogram NN interval.
    Lebar bin otomatis menyesuaikan resolusi sampling: max(7.8125 ms, 1000/fs).
    """
    bin_width = max(1000.0 / 128.0, 1000.0 / fs)
    min_val = np.floor(np.min(nn_ms) / bin_width) * bin_width - bin_width / 2.0
    max_val = np.ceil(np.max(nn_ms) / bin_width) * bin_width + bin_width * 1.5
    bins = np.arange(min_val, max_val + bin_width, bin_width)

    counts, edges = np.histogram(nn_ms, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    peak_idx = int(np.argmax(counts))
    X = float(centers[peak_idx])
    Y = float(counts[peak_idx])

    # 1. HRV Triangular Index (HTI)
    hti = float(len(nn_ms) / Y) if Y > 0 else float("nan")

    # 2. TINN: Cari alas segitiga [N, M] yang meminimalkan sum((counts - q)^2)
    best_err = np.inf
    best_N, best_M = float(centers[0]), float(centers[-1])
    left_candidates = (
        centers[:peak_idx] if peak_idx > 0 else np.array([centers[0] - bin_width])
    )
    right_candidates = (
        centers[peak_idx + 1 :]
        if peak_idx < len(centers) - 1
        else np.array([centers[-1] + bin_width])
    )

    for N in left_candidates:
        denom_l = X - N
        if denom_l <= 0:
            continue
        q_left = np.where((centers >= N) & (centers <= X), Y * (centers - N) / denom_l, 0.0)
        for M in right_candidates:
            denom_r = M - X
            if denom_r <= 0:
                continue
            q_right = np.where((centers > X) & (centers <= M), Y * (M - centers) / denom_r, 0.0)
            q = q_left + q_right
            err = float(np.sum((counts - q) ** 2))
            if err < best_err:
                best_err = err
                best_N, best_M = float(N), float(M)

    tinn = float(best_M - best_N)
    hist_info = {
        "counts": counts,
        "edges": edges,
        "centers": centers,
        "X": X,
        "Y": Y,
        "N": best_N,
        "M": best_M,
        "bin_width": bin_width,
    }
    return hti, tinn, hist_info


def welch_psd_manual(
    nn_times: np.ndarray,
    nn_ms: np.ndarray,
    fs_interp: float = 4.0,
    nperseg: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Manual Welch Periodogram (Pure NumPy) dengan Linear Detrending:
    1. Resampling NN interval ke grid seragam 4 Hz (linear interpolation)
    2. Global Linear Detrending (np.polyfit derajat 1) untuk menekan tren non-stasioner
    3. Segmentasi 50% overlap + Per-segment Linear Detrending + Hann window
    4. Rata-rata periodogram -> One-sided PSD (ms^2 / Hz)
    """
    t_uniform = np.arange(nn_times[0], nn_times[-1], 1.0 / fs_interp)
    if len(t_uniform) < 8:
        freqs = np.fft.rfftfreq(1024, d=1.0 / fs_interp)
        return freqs, np.zeros_like(freqs)

    nn_uniform = np.interp(t_uniform, nn_times, nn_ms)

    # Global linear detrending
    coeffs = np.polyfit(t_uniform, nn_uniform, 1)
    nn_detrend = nn_uniform - np.polyval(coeffs, t_uniform)

    L = min(nperseg, len(nn_detrend))
    step = max(1, L // 2)  # 50% overlap

    # Hann window manual
    n_idx = np.arange(L)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / max(1, L - 1)))
    win_norm = float(np.sum(window ** 2))

    nfft = max(1024, int(2 ** np.ceil(np.log2(L))))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_interp)

    psd_list = []
    x_seg = np.arange(L)
    for start in range(0, len(nn_detrend) - L + 1, step):
        seg = nn_detrend[start : start + L]
        c_seg = np.polyfit(x_seg, seg, 1)
        seg = (seg - np.polyval(c_seg, x_seg)) * window

        fft_seg = np.fft.rfft(seg, n=nfft)
        p = (np.abs(fft_seg) ** 2) / (fs_interp * win_norm)
        p[1:-1] *= 2.0  # One-sided scaling
        psd_list.append(p)

    psd = np.mean(psd_list, axis=0)
    return freqs, psd


# =====================================================================
# 3. EKSTRAKSI 24 FITUR HRV LENGKAP
# =====================================================================
DOMAIN_LABELS = (
    ["Time Domain"] * 13
    + ["Frequency Domain"] * 8
    + ["Non-Linear"] * 3
)


def extract_hrv_features(
    nn_ms: np.ndarray,
    nn_times: np.ndarray,
    fs: float = 50.0,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Ekstraksi manual seluruh 24 fitur HRV (Time, Frequency, Non-Linear)."""
    if len(nn_ms) < 5:
        raise ValueError(
            f"Jumlah NN interval valid terlalu sedikit ({len(nn_ms)} beat). "
            "Periksa frekuensi sampling (FS), kolom amplitudo, atau parameter filter."
        )

    N = len(nn_ms)
    mean_nn = float(np.mean(nn_ms))
    diff_nn = np.diff(nn_ms)

    # ------------------------------------------
    # 1. TIME DOMAIN (13 Fitur)
    # ------------------------------------------
    sdnn = float(np.sqrt(np.sum((nn_ms - mean_nn) ** 2) / (N - 1)))

    # SDANN & SDNN Index (Adaptif: 5 menit jika durasi >= 10 menit, else 1 menit)
    total_dur = float(nn_times[-1] - nn_times[0])
    seg_len = 300.0 if total_dur >= 600.0 else 60.0
    seg_means, seg_stds = [], []
    t_start = float(nn_times[0])
    while t_start + seg_len <= nn_times[-1] + 1e-6:
        mask = (nn_times >= t_start) & (nn_times < t_start + seg_len)
        seg_vals = nn_ms[mask]
        if len(seg_vals) >= 2:
            seg_means.append(float(np.mean(seg_vals)))
            seg_stds.append(float(np.std(seg_vals, ddof=1)))
        t_start += seg_len

    sdann = float(np.std(seg_means, ddof=1)) if len(seg_means) >= 2 else float("nan")
    sdnn_index = float(np.mean(seg_stds)) if len(seg_stds) >= 1 else float("nan")

    rmssd = float(np.sqrt(np.mean(diff_nn ** 2)))
    sdsd = float(np.std(diff_nn, ddof=1))
    nn50 = int(np.sum(np.abs(diff_nn) > 50.0))
    pnn50 = float((nn50 / (N - 1)) * 100.0)
    mean_hr = float(60000.0 / mean_nn)
    hti, tinn, hist_info = compute_tinn_and_hti(nn_ms, fs=fs)
    cvnn = float(sdnn / mean_nn)
    cvsd = float(rmssd / mean_nn)
    std_pop = float(np.std(nn_ms, ddof=0))
    skewness = (
        float(np.mean(((nn_ms - mean_nn) / std_pop) ** 3))
        if std_pop > 0
        else float("nan")
    )

    # ------------------------------------------
    # 2. FREQUENCY DOMAIN (8 Fitur)
    # ------------------------------------------
    freqs, psd = welch_psd_manual(nn_times, nn_ms, fs_interp=4.0, nperseg=256)

    vlf_mask = (freqs >= 0.003) & (freqs < 0.04)
    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
    tp_mask = (freqs >= 0.0) & (freqs <= 0.40)

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    tp = float(trapz_fn(psd[tp_mask], freqs[tp_mask]))
    vlf_power = float(trapz_fn(psd[vlf_mask], freqs[vlf_mask]))
    lf_power = float(trapz_fn(psd[lf_mask], freqs[lf_mask]))
    hf_power = float(trapz_fn(psd[hf_mask], freqs[hf_mask]))

    lf_hf_ratio = float(lf_power / hf_power) if hf_power > 0 else float("nan")
    lf_nu = (
        float((lf_power / (lf_power + hf_power)) * 100.0)
        if (lf_power + hf_power) > 0
        else float("nan")
    )
    hf_nu = (
        float((hf_power / (lf_power + hf_power)) * 100.0)
        if (lf_power + hf_power) > 0
        else float("nan")
    )

    peak_lf = float(freqs[lf_mask][int(np.argmax(psd[lf_mask]))])
    peak_hf = float(freqs[hf_mask][int(np.argmax(psd[hf_mask]))])

    # ------------------------------------------
    # 3. NON-LINEAR METHODS (3 Fitur)
    # ------------------------------------------
    sd1 = float(np.sqrt(0.5 * (sdsd ** 2)))
    sd2 = float(np.sqrt(max(0.0, 2.0 * (sdnn ** 2) - 0.5 * (sdsd ** 2))))
    sd1_sd2 = float(sd1 / sd2) if sd2 > 0 else float("nan")

    features: Dict[str, float] = {
        # Time Domain (13)
        "SDNN (ms)": sdnn,
        "SDANN (ms)": sdann,
        "SDNN Index (ms)": sdnn_index,
        "RMSSD (ms)": rmssd,
        "SDSD (ms)": sdsd,
        "NN50 (count)": float(nn50),
        "pNN50 (%)": pnn50,
        "Mean HR (bpm)": mean_hr,
        "HTI": hti,
        "TINN (ms)": tinn,
        "CVNN": cvnn,
        "CVSD": cvsd,
        "Skewness": skewness,
        # Frequency Domain (8)
        "TP (ms²)": tp,
        "Total Power LF (ms²)": lf_power,
        "Total Power HF (ms²)": hf_power,
        "LF/HF Ratio": lf_hf_ratio,
        "LF (n.u.)": lf_nu,
        "HF (n.u.)": hf_nu,
        "Peak Freq LF (Hz)": peak_lf,
        "Peak Freq HF (Hz)": peak_hf,
        # Non-Linear (3)
        "SD1 (ms)": sd1,
        "SD2 (ms)": sd2,
        "SD1/SD2": sd1_sd2,
    }

    extras: Dict[str, Any] = {
        "hist_info": hist_info,
        "freqs": freqs,
        "psd": psd,
        "seg_len": seg_len,
        "vlf_power": vlf_power,
    }
    return features, extras


def process_subject(
    signal: np.ndarray,
    fs: float = 50.0,
    lowcut: float = 0.5,
    highcut: float = 5.0,
    min_dist_sec: float = 0.35,
    min_rr: float = 300.0,
    max_rr: float = 2000.0,
    dev_thresh: float = 0.25,
) -> Dict[str, Any]:
    """Menjalankan seluruh pipeline (filter -> peaks -> NN -> 24 fitur) untuk satu subjek."""
    peaks, sig_clean = detect_peaks_adaptive(
        signal,
        fs=fs,
        lowcut=lowcut,
        highcut=highcut,
        min_dist_sec=min_dist_sec,
    )
    rr_ms, nn_ms, nn_times, valid_mask = rr_to_nn(
        peaks,
        fs=fs,
        min_rr=min_rr,
        max_rr=max_rr,
        dev_thresh=dev_thresh,
    )
    features, extras = extract_hrv_features(nn_ms, nn_times, fs=fs)
    return {
        "raw": np.asarray(signal, dtype=float),
        "sig_clean": sig_clean,
        "peaks": peaks,
        "rr_ms": rr_ms,
        "nn_ms": nn_ms,
        "nn_times": nn_times,
        "valid_mask": valid_mask,
        "n_outliers": int(len(rr_ms) - len(nn_ms)),
        "features": features,
        "extras": extras,
    }


def classify_autonomic_zone(lf_nu: float) -> Tuple[str, str]:
    """Klasifikasi zona keseimbangan otonom berdasarkan LF (n.u.) sesuai Autonomic Balance Diagram."""
    if np.isnan(lf_nu):
        return "Tidak Terdefinisi", "#64748B"
    if lf_nu < 40.0:
        return "Dominan Parasimpatis (Relaks)", "#2A9D8F"
    if lf_nu <= 65.0:
        return "Seimbang (Autonomic Balance)", "#E9A03B"
    return "Dominan Simpatis (Arousal/Stres)", "#E63946"


# =====================================================================
# 4. LOADER CSV & GENERATOR DATA DEMO PPG SINTETIS
# =====================================================================
def read_csv_dataframe(source: Any) -> pd.DataFrame:
    """Membaca file CSV dari path atau uploaded BytesIO secara fleksibel."""
    if isinstance(source, (str, Path)):
        return pd.read_csv(source)
    if hasattr(source, "seek"):
        source.seek(0)
    raw_bytes = source.read()
    return pd.read_csv(io.BytesIO(raw_bytes))


def extract_amplitude_from_df(
    df: pd.DataFrame,
    col_name: str | None = None,
) -> Tuple[np.ndarray, str]:
    """
    Mengambil sinyal amplitudo dari DataFrame.
    Default: kolom kedua (indeks 1) seperti notebook asli, atau kolom pertama jika hanya 1 kolom.
    """
    if col_name and col_name in df.columns:
        chosen = col_name
    elif len(df.columns) >= 2:
        chosen = df.columns[1]
    else:
        chosen = df.columns[0]

    vals = pd.to_numeric(df[chosen], errors="coerce").dropna().values.astype(float)
    if len(vals) < 10:
        raise ValueError(f"Kolom '{chosen}' tidak berisi cukup data numerik valid.")
    return vals, str(chosen)


def _synthesize_ppg_subject(
    fs: float,
    duration_sec: float,
    base_hr_bpm: float,
    lf_amp_ms: float,
    hf_amp_ms: float,
    vlf_amp_ms: float,
    noise_std: float,
    seed: int,
) -> np.ndarray:
    """Menghasilkan sinyal PPG sintetis 5 menit dengan modulasi HRV (VLF, LF, HF) realistis."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    t = np.arange(n_samples) / fs

    # Bangun deret waktu detak jantung (beat times) dengan variasi VLF + LF + HF
    mean_rr = 60.0 / base_hr_bpm
    beat_times = [0.4]
    cur_t = 0.4
    phase_vlf = rng.uniform(0, 2 * np.pi)
    phase_lf = rng.uniform(0, 2 * np.pi)
    phase_hf = rng.uniform(0, 2 * np.pi)

    while cur_t < duration_sec + 1.0:
        mod_ms = (
            vlf_amp_ms * np.sin(2.0 * np.pi * 0.015 * cur_t + phase_vlf)
            + lf_amp_ms * np.sin(2.0 * np.pi * 0.095 * cur_t + phase_lf)
            + hf_amp_ms * np.sin(2.0 * np.pi * 0.24 * cur_t + phase_hf)
            + rng.normal(0.0, 8.0)
        )
        rr_sec = np.clip(mean_rr + mod_ms / 1000.0, 0.42, 1.45)
        cur_t += rr_sec
        beat_times.append(cur_t)

    # Susun morfologi pulsa PPG (puncak sistolik + dicrotic notch kecil)
    ppg = np.zeros(n_samples, dtype=float)
    for bt in beat_times:
        idx0 = max(0, int((bt - 0.35) * fs))
        idx1 = min(n_samples, int((bt + 0.55) * fs))
        if idx0 >= idx1:
            continue
        dt = t[idx0:idx1] - bt
        amp_var = 1.0 + 0.08 * np.sin(2.0 * np.pi * 0.22 * bt)
        systolic = 1100.0 * amp_var * np.exp(-0.5 * (dt / 0.065) ** 2)
        dicrotic = 260.0 * amp_var * np.exp(-0.5 * ((dt - 0.19) / 0.085) ** 2)
        ppg[idx0:idx1] += systolic + dicrotic

    # Tambahkan baseline wander lambat + sedikit noise sensor
    baseline = 180.0 * np.sin(2.0 * np.pi * 0.08 * t) + 120.0 * np.sin(2.0 * np.pi * 0.012 * t)
    noise = rng.normal(0.0, noise_std, size=n_samples)
    return 2500.0 + ppg + baseline + noise


def generate_demo_subjects(
    fs: float = 50.0,
    duration_sec: float = 300.0,
) -> Dict[str, np.ndarray]:
    """Menghasilkan 4 subjek PPG demo (durasi 5 menit) yang mewakili spektrum keseimbangan otonom."""
    profiles = {
        "Demo A (Relaks)": dict(
            base_hr_bpm=64.0, lf_amp_ms=16.0, hf_amp_ms=48.0, vlf_amp_ms=22.0, noise_std=25.0, seed=101
        ),
        "Demo B (Seimbang)": dict(
            base_hr_bpm=72.0, lf_amp_ms=34.0, hf_amp_ms=30.0, vlf_amp_ms=26.0, noise_std=28.0, seed=202
        ),
        "Demo C (Arousal Ringan)": dict(
            base_hr_bpm=86.0, lf_amp_ms=38.0, hf_amp_ms=20.0, vlf_amp_ms=18.0, noise_std=30.0, seed=303
        ),
        "Demo D (Dominan Simpatis)": dict(
            base_hr_bpm=95.0, lf_amp_ms=36.0, hf_amp_ms=12.0, vlf_amp_ms=15.0, noise_std=32.0, seed=404
        ),
    }
    return {
        name: _synthesize_ppg_subject(fs=fs, duration_sec=duration_sec, **cfg)
        for name, cfg in profiles.items()
    }


def clean_subject_name(filename: str) -> str:
    """Merapikan nama file CSV menjadi label subjek yang bersih."""
    stem = Path(filename).stem
    for suffix in ("-data", "_data", " data"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    if stem.lower() in ("op", "j"):
        return stem.upper()
    return stem.replace("_", " ").replace("-", " ").strip().title() or filename
