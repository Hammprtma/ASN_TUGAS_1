"""
app.py — Dashboard Streamlit Analisis Heart Rate Variability (HRV) Manual.

Final Project ASN — Kelompok 1
Seluruh algoritma pemrosesan sinyal (FFT Bandpass, Adaptive Peak Detection,
Koreksi NN Interval, TINN & HTI, Welch PSD + Linear Detrending, dan 24 Fitur HRV)
diimplementasikan secara manual menggunakan Pure NumPy & Pandas.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import streamlit as st

from hrv_core import (
    DOMAIN_LABELS,
    classify_autonomic_zone,
    clean_subject_name,
    extract_amplitude_from_df,
    generate_demo_subjects,
    process_subject,
    read_csv_dataframe,
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"

# =====================================================================
# KONFIGURASI HALAMAN & STYLE
# =====================================================================
st.set_page_config(
    page_title="HRV Analyzer — FP ASN Kelompok 1",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
        }
        div[data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #1D3557;
            font-size: 1.5rem !important;
            font-weight: 700;
        }
        .zone-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# FUNGSI UTILITAS & PLOTTING (SESUAI NOTEBOOK ASLI)
# =====================================================================
def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return buf.getvalue()


def list_local_csv_files() -> list[Path]:
    files: list[Path] = []
    if DATA_DIR.exists():
        files.extend(sorted(DATA_DIR.glob("*.csv")))
    files.extend(sorted(APP_DIR.glob("*.csv")))
    # Hindari duplikat jika ada nama sama
    seen = set()
    unique: list[Path] = []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            unique.append(f)
    return unique


@st.cache_data(show_spinner=False)
def cached_demo_signals(fs: float) -> Dict[str, np.ndarray]:
    return generate_demo_subjects(fs=fs, duration_sec=300.0)


@st.cache_data(show_spinner=False)
def cached_process_all(
    signals_items: tuple[tuple[str, bytes], ...],
    fs: float,
    lowcut: float,
    highcut: float,
    min_dist_sec: float,
    min_rr: float,
    max_rr: float,
    dev_thresh: float,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    results: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    for name, raw_bytes in signals_items:
        sig = np.frombuffer(raw_bytes, dtype=np.float64)
        try:
            results[name] = process_subject(
                sig,
                fs=fs,
                lowcut=lowcut,
                highcut=highcut,
                min_dist_sec=min_dist_sec,
                min_rr=min_rr,
                max_rr=max_rr,
                dev_thresh=dev_thresh,
            )
        except Exception as exc:
            errors[name] = str(exc)
    return results, errors


def build_verification_figure(
    results: Dict[str, Dict[str, Any]],
    fs: float,
    zoom_sec: float = 10.0,
) -> plt.Figure:
    plt.style.use("seaborn-v0_8-whitegrid")
    n_subj = len(results)
    ncols = 1 if n_subj == 1 else 2
    nrows = math.ceil(n_subj / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14.5, max(3.8, 3.5 * nrows)),
        dpi=115,
        facecolor="white",
        squeeze=False,
    )
    fig.suptitle(
        f"Verifikasi Pre-processing & Deteksi Puncak (Cuplikan {zoom_sec:.0f} Detik)",
        fontsize=13.5,
        fontweight="bold",
        color="#1D3557",
        y=0.99,
    )

    flat_axes = axes.flat
    for ax, (name, res) in zip(flat_axes, results.items()):
        sig_c = res["sig_clean"]
        zoom_samples = min(len(sig_c), int(round(zoom_sec * fs)))
        t_zoom = np.arange(zoom_samples) / fs
        p_zoom = res["peaks"][res["peaks"] < zoom_samples]

        ax.plot(t_zoom, sig_c[:zoom_samples], color="#2B5B84", linewidth=1.3, label="Sinyal Terfilter")
        ax.scatter(
            p_zoom / fs,
            sig_c[p_zoom],
            color="#E63946",
            s=42,
            zorder=5,
            label="Puncak Terdeteksi",
        )
        mean_hr = res["features"]["Mean HR (bpm)"]
        ax.set_title(
            f"Subjek: {name} (Mean HR: {mean_hr:.1f} bpm)",
            fontsize=11,
            fontweight="bold",
            color="#1D3557",
        )
        ax.set_xlabel("Waktu (detik)", fontsize=9)
        ax.set_ylabel("Amplitudo", fontsize=9)
        ax.legend(loc="upper right", fontsize=8, frameon=True)
        ax.grid(True, linestyle=":", alpha=0.6)

    for ax in flat_axes[n_subj:]:
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def build_subject_dashboard_figure(
    name: str,
    res: Dict[str, Any],
    fs: float,
    zoom_sec: float = 10.0,
) -> plt.Figure:
    """Dashboard 5 panel HRV sesuai notebook asli."""
    plt.style.use("seaborn-v0_8-whitegrid")

    sig_clean = res["sig_clean"]
    peaks = res["peaks"]
    nn_ms = res["nn_ms"]
    nn_times = res["nn_times"]
    feats = res["features"]
    extras = res["extras"]
    hist_info = extras["hist_info"]
    freqs = extras["freqs"]
    psd = extras["psd"]

    fig = plt.figure(figsize=(15, 11.5), dpi=115, facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.95, 1.0, 1.05], hspace=0.38, wspace=0.22)

    fig.suptitle(
        f"HRV Analysis Dashboard — Subjek: {name}  |  "
        f"Mean HR: {feats['Mean HR (bpm)']:.1f} bpm  •  SDNN: {feats['SDNN (ms)']:.1f} ms  •  "
        f"RMSSD: {feats['RMSSD (ms)']:.1f} ms  •  LF/HF: {feats['LF/HF Ratio']:.2f}",
        fontsize=13,
        fontweight="bold",
        color="#1D3557",
        y=0.985,
    )

    # PANEL 1: HRV Tachogram
    ax1 = fig.add_subplot(gs[0, :])
    mean_nn = float(np.mean(nn_ms))
    sdnn = feats["SDNN (ms)"]
    ax1.plot(nn_times, nn_ms, color="#1D3557", linewidth=1.2, label="NN Interval")
    ax1.axhline(mean_nn, color="#E76F51", linestyle="--", linewidth=1.2, label=f"Mean NN ({mean_nn:.1f} ms)")
    ax1.fill_between(
        nn_times,
        mean_nn - sdnn,
        mean_nn + sdnn,
        color="#A8DADC",
        alpha=0.35,
        label=f"±1 SDNN ({sdnn:.1f} ms)",
    )
    ax1.set_title("1. HRV Tachogram (Fluktuasi NN Interval)", fontsize=11, fontweight="bold", color="#1D3557", loc="left")
    ax1.set_xlabel("Waktu (detik)", fontsize=9.5)
    ax1.set_ylabel("NN Interval (ms)", fontsize=9.5)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, ncol=3)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # PANEL 2: Sinyal Terfilter & Deteksi Puncak
    ax2 = fig.add_subplot(gs[1, 0])
    zoom_samples = min(len(sig_clean), int(round(zoom_sec * fs)))
    t_zoom = np.arange(zoom_samples) / fs
    p_zoom = peaks[peaks < zoom_samples]
    ax2.plot(t_zoom, sig_clean[:zoom_samples], color="#457B9D", linewidth=1.25, label="Sinyal Terfilter")
    ax2.scatter(p_zoom / fs, sig_clean[p_zoom], color="#E63946", s=42, zorder=5, label="Puncak Terdeteksi")
    ax2.set_title(
        f"2. Sinyal Terfilter & Deteksi Puncak ({zoom_sec:.0f} Detik)",
        fontsize=11,
        fontweight="bold",
        color="#1D3557",
        loc="left",
    )
    ax2.set_xlabel("Waktu (detik)", fontsize=9.5)
    ax2.set_ylabel("Amplitudo", fontsize=9.5)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    # PANEL 3: HRV Histogram & Segitiga TINN
    ax3 = fig.add_subplot(gs[1, 1])
    bw = hist_info["bin_width"]
    ax3.bar(
        hist_info["centers"],
        hist_info["counts"],
        width=bw * 0.88,
        color="#457B9D",
        alpha=0.72,
        edgecolor="#1D3557",
        linewidth=0.7,
        label=f"Histogram (bin {bw:.1f} ms)",
    )
    tri_x = [hist_info["N"], hist_info["X"], hist_info["M"]]
    tri_y = [0, hist_info["Y"], 0]
    ax3.plot(tri_x, tri_y, color="#E76F51", linewidth=2.2, label=f"TINN = {feats['TINN (ms)']:.1f} ms")
    ax3.scatter([hist_info["X"]], [hist_info["Y"]], color="#E63946", s=45, zorder=5)
    ax3.set_title(f"3. HRV Histogram & TINN (HTI = {feats['HTI']:.2f})", fontsize=11, fontweight="bold", color="#1D3557", loc="left")
    ax3.set_xlabel("NN Interval (ms)", fontsize=9.5)
    ax3.set_ylabel("Jumlah Detak (Count)", fontsize=9.5)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax3.grid(True, linestyle=":", alpha=0.6)

    # PANEL 4: Spektrum PSD Welch
    ax4 = fig.add_subplot(gs[2, 0])
    f_mask = freqs <= 0.45
    f_plot, p_plot = freqs[f_mask], psd[f_mask]
    ax4.plot(f_plot, p_plot, color="#1D3557", linewidth=1.4)

    vlf_m = (f_plot >= 0.003) & (f_plot <= 0.04)
    lf_m = (f_plot >= 0.04) & (f_plot <= 0.15)
    hf_m = (f_plot >= 0.15) & (f_plot <= 0.40)

    ax4.fill_between(f_plot[vlf_m], p_plot[vlf_m], color="#B0BEC5", alpha=0.55, label="VLF (0.003–0.04 Hz)")
    ax4.fill_between(f_plot[lf_m], p_plot[lf_m], color="#F4A261", alpha=0.65, label=f"LF ({feats['LF (n.u.)']:.1f} n.u.)")
    ax4.fill_between(f_plot[hf_m], p_plot[hf_m], color="#2A9D8F", alpha=0.60, label=f"HF ({feats['HF (n.u.)']:.1f} n.u.)")

    p_lf_val = p_plot[int(np.argmin(np.abs(f_plot - feats["Peak Freq LF (Hz)"])))]
    p_hf_val = p_plot[int(np.argmin(np.abs(f_plot - feats["Peak Freq HF (Hz)"])))]
    ax4.scatter([feats["Peak Freq LF (Hz)"]], [p_lf_val], color="#D62828", s=45, zorder=5)
    ax4.scatter([feats["Peak Freq HF (Hz)"]], [p_hf_val], color="#005F73", s=45, zorder=5)

    ax4.set_title(
        f"4. Spektrum PSD Welch (LF/HF = {feats['LF/HF Ratio']:.2f})",
        fontsize=11,
        fontweight="bold",
        color="#1D3557",
        loc="left",
    )
    ax4.set_xlabel("Frekuensi (Hz)", fontsize=9.5)
    ax4.set_ylabel("PSD (ms²/Hz)", fontsize=9.5)
    ax4.set_xlim(0, 0.45)
    ax4.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax4.grid(True, linestyle=":", alpha=0.6)

    # PANEL 5: Poincaré Plot
    ax5 = fig.add_subplot(gs[2, 1])
    x_nn = nn_ms[:-1]
    y_nn = nn_ms[1:]
    cx, cy = float(np.mean(x_nn)), float(np.mean(y_nn))
    sd1, sd2 = feats["SD1 (ms)"], feats["SD2 (ms)"]

    ax5.scatter(x_nn, y_nn, color="#2A9D8F", alpha=0.55, s=22, edgecolors="none", label=r"Pasangan ($NN_n$, $NN_{n+1}$)")
    lims = [min(float(np.min(x_nn)), float(np.min(y_nn))) - 30, max(float(np.max(x_nn)), float(np.max(y_nn))) + 30]
    ax5.plot(lims, lims, color="#94A3B8", linestyle="--", linewidth=1.0, label="Garis Identitas")

    ellipse = Ellipse(
        (cx, cy),
        width=2 * sd2,
        height=2 * sd1,
        angle=45,
        edgecolor="#E76F51",
        facecolor="#F4A261",
        alpha=0.22,
        linewidth=2.0,
    )
    ellipse_edge = Ellipse(
        (cx, cy),
        width=2 * sd2,
        height=2 * sd1,
        angle=45,
        edgecolor="#E76F51",
        facecolor="none",
        linewidth=1.8,
    )
    ax5.add_patch(ellipse)
    ax5.add_patch(ellipse_edge)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    ax5.plot([cx, cx - sd1 * inv_sqrt2], [cy, cy + sd1 * inv_sqrt2], color="#D62828", linewidth=2.2, label=f"SD1 = {sd1:.1f} ms")
    ax5.plot([cx, cx + sd2 * inv_sqrt2], [cy, cy + sd2 * inv_sqrt2], color="#1D3557", linewidth=2.2, label=f"SD2 = {sd2:.1f} ms")

    ax5.set_title(f"5. Poincaré Plot (SD1/SD2 = {feats['SD1/SD2']:.2f})", fontsize=11, fontweight="bold", color="#1D3557", loc="left")
    ax5.set_xlabel(r"$NN_n$ (ms)", fontsize=9.5)
    ax5.set_ylabel(r"$NN_{n+1}$ (ms)", fontsize=9.5)
    ax5.set_xlim(lims)
    ax5.set_ylim(lims)
    ax5.set_aspect("equal", adjustable="box")
    ax5.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax5.grid(True, linestyle=":", alpha=0.6)

    return fig


def build_abd_figure(results: Dict[str, Dict[str, Any]]) -> plt.Figure:
    """Autonomic Balance Diagram (LF n.u. vs HF n.u.)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.2, 6.4), dpi=115, facecolor="white")

    palette = ["#1D3557", "#E76F51", "#2A9D8F", "#9B5DE5", "#E9C46A", "#0077B6", "#D62828", "#6A4C93"]
    markers = ["o", "s", "^", "D", "P", "X", "v", "*"]

    ax.axvspan(0, 40, color="#2A9D8F", alpha=0.09, label="Zona Dominan Parasimpatis (Relaks)")
    ax.axvspan(40, 65, color="#F4A261", alpha=0.10, label="Zona Seimbang (Autonomic Balance)")
    ax.axvspan(65, 100, color="#E63946", alpha=0.09, label="Zona Dominan Simpatis (Arousal/Stres)")

    x_ref = np.linspace(0, 100, 100)
    ax.plot(x_ref, 100 - x_ref, color="#94A3B8", linestyle="--", linewidth=1.2, alpha=0.75)

    lf_vals, hf_vals = [], []
    offsets = [(10, 10), (10, -28), (-95, 12), (10, 16)]
    for idx, (name, res) in enumerate(results.items()):
        feats = res["features"]
        lf_nu = feats["LF (n.u.)"]
        hf_nu = feats["HF (n.u.)"]
        ratio = feats["LF/HF Ratio"]
        if np.isnan(lf_nu) or np.isnan(hf_nu):
            continue
        lf_vals.append(lf_nu)
        hf_vals.append(hf_nu)

        col = palette[idx % len(palette)]
        mk = markers[idx % len(markers)]
        dx, dy = offsets[idx % len(offsets)]

        ax.scatter(lf_nu, hf_nu, color=col, marker=mk, s=135, edgecolor="white", linewidth=1.5, zorder=5)
        ax.annotate(
            f"{name}\n(LF/HF = {ratio:.2f})",
            xy=(lf_nu, hf_nu),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=col, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
        )

    xmin = min(20.0, (min(lf_vals) - 10.0) if lf_vals else 20.0)
    xmax = max(90.0, (max(lf_vals) + 12.0) if lf_vals else 90.0)
    ymin = min(10.0, (min(hf_vals) - 10.0) if hf_vals else 10.0)
    ymax = max(80.0, (max(hf_vals) + 12.0) if hf_vals else 80.0)

    ax.set_title(
        f"Autonomic Balance Diagram (ABD) — Perbandingan {len(results)} Subjek",
        fontsize=13,
        fontweight="bold",
        color="#1D3557",
        pad=12,
    )
    ax.set_xlabel("Sympathetic Activity — LF (n.u.) [%]", fontsize=10.5, fontweight="bold", color="#1D3557")
    ax.set_ylabel("Parasympathetic Activity — HF (n.u.) [%]", fontsize=10.5, fontweight="bold", color="#1D3557")
    ax.set_xlim(max(0.0, xmin), min(100.0, xmax))
    ax.set_ylim(max(0.0, ymin), min(100.0, ymax))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    fig.tight_layout()
    return fig


def build_comparison_bars_figure(results: Dict[str, Dict[str, Any]]) -> plt.Figure:
    """Bar chart perbandingan 4 metrik HRV utama antar subjek."""
    plt.style.use("seaborn-v0_8-whitegrid")
    names = list(results.keys())
    metrics = [
        ("Mean HR (bpm)", "#457B9D"),
        ("SDNN (ms)", "#1D3557"),
        ("RMSSD (ms)", "#2A9D8F"),
        ("LF/HF Ratio", "#E76F51"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6), dpi=115, facecolor="white")
    for ax, (metric, col) in zip(axes, metrics):
        vals = [results[n]["features"][metric] for n in names]
        bars = ax.bar(names, vals, color=col, alpha=0.85, edgecolor="#1E293B", linewidth=0.6)
        ax.set_title(metric, fontsize=10.5, fontweight="bold", color="#1D3557")
        ax.tick_params(axis="x", rotation=22, labelsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E293B",
                )
    fig.tight_layout()
    return fig


# =====================================================================
# SIDEBAR — SUMBER DATA & PARAMETER FILTER
# =====================================================================
st.sidebar.title("❤️ HRV Analyzer")
st.sidebar.caption("FP ASN Kelompok 1 — Pure NumPy/Pandas")

local_csvs = list_local_csv_files()
source_options = ["Upload CSV (Multi-Subjek)"]
if local_csvs:
    source_options.append(f"Folder Lokal ({len(local_csvs)} CSV)")
source_options.append("Data Demo (4 Subjek PPG)")

default_source_idx = 1 if local_csvs else len(source_options) - 1
data_source = st.sidebar.radio("Sumber Data", source_options, index=default_source_idx)

st.sidebar.divider()
st.sidebar.subheader("⚙️ Parameter Sinyal")

signal_preset = st.sidebar.selectbox(
    "Preset Sinyal",
    ["PPG (0.5 – 5.0 Hz)", "ECG (0.5 – 15.0 Hz)", "Kustom"],
    index=0,
)
default_low = 0.5
default_high = 5.0 if signal_preset.startswith("PPG") else 15.0

fs = st.sidebar.number_input("Frekuensi Sampling FS (Hz)", min_value=10.0, max_value=1000.0, value=50.0, step=5.0)
c1, c2 = st.sidebar.columns(2)
lowcut = c1.number_input("Lowcut (Hz)", min_value=0.05, max_value=5.0, value=default_low, step=0.1)
highcut = c2.number_input("Highcut (Hz)", min_value=1.0, max_value=float(fs / 2.0 - 0.5), value=min(default_high, float(fs / 2.0 - 0.5)), step=0.5)
min_dist_sec = st.sidebar.slider("Refractory Period (detik)", min_value=0.20, max_value=0.80, value=0.35, step=0.05)

with st.sidebar.expander("Filter Koreksi NN Interval", expanded=False):
    min_rr = st.number_input("Min RR Fisiologis (ms)", min_value=200.0, max_value=600.0, value=300.0, step=20.0)
    max_rr = st.number_input("Max RR Fisiologis (ms)", min_value=1000.0, max_value=3000.0, value=2000.0, step=100.0)
    dev_thresh = st.slider("Batas Deviasi Median Lokal (%)", min_value=5, max_value=50, value=25, step=5) / 100.0
    zoom_sec = st.slider("Cuplikan Plot Sinyal (detik)", min_value=5, max_value=30, value=10, step=5)


# =====================================================================
# MUAT DATASET SESUAI PILIHAN SIDEBAR
# =====================================================================
raw_signals: Dict[str, np.ndarray] = {}
load_info: list[str] = []

if data_source == "Upload CSV (Multi-Subjek)":
    uploaded_files = st.sidebar.file_uploader(
        "Upload 1 atau lebih file CSV",
        type=["csv"],
        accept_multiple_files=True,
        help="Contoh: abiel-data.csv, op.csv, jeremia-data.csv, j.csv. Secara default kolom ke-2 dipakai sebagai amplitudo.",
    )
    if uploaded_files:
        col_override = st.sidebar.text_input(
            "Nama Kolom Amplitudo (opsional)",
            value="",
            placeholder="Kosong = kolom ke-2 otomatis",
        ).strip() or None
        for uf in uploaded_files:
            subj = clean_subject_name(uf.name)
            try:
                df_tmp = read_csv_dataframe(uf)
                sig, used_col = extract_amplitude_from_df(df_tmp, col_name=col_override)
                raw_signals[subj] = sig
                load_info.append(f"**{subj}** (`{uf.name}`, kolom `{used_col}`, {len(sig):,} sampel)")
            except Exception as exc:
                st.error(f"Gagal membaca `{uf.name}`: {exc}")

elif data_source.startswith("Folder Lokal"):
    selected_paths = st.sidebar.multiselect(
        "Pilih file CSV lokal",
        options=local_csvs,
        default=local_csvs,
        format_func=lambda p: p.name,
    )
    for path in selected_paths:
        subj = clean_subject_name(path.name)
        try:
            df_tmp = read_csv_dataframe(path)
            sig, used_col = extract_amplitude_from_df(df_tmp)
            raw_signals[subj] = sig
            load_info.append(f"**{subj}** (`{path.name}`, kolom `{used_col}`, {len(sig):,} sampel)")
        except Exception as exc:
            st.error(f"Gagal membaca `{path.name}`: {exc}")

else:
    raw_signals = cached_demo_signals(fs=float(fs))
    for subj, sig in raw_signals.items():
        load_info.append(f"**{subj}** (sintetis PPG, {len(sig):,} sampel)")


# =====================================================================
# HEADER UTAMA
# =====================================================================
st.title("❤️ Heart Rate Variability (HRV) Analysis Dashboard")
st.caption(
    "Final Project ASN Kelompok 1 — Pre-processing FFT Bandpass, Deteksi Puncak Adaptif, "
    "Koreksi NN Interval, Ekstraksi 24 Fitur HRV (Time, Frequency, Non-Linear), dan Autonomic Balance Diagram."
)

if not raw_signals:
    st.info(
        "Unggah satu atau beberapa file CSV melalui panel **Sidebar** di kiri "
        "(misalnya `abiel-data.csv`, `op.csv`, `jeremia-data.csv`, `j.csv`), "
        "atau pilih **Data Demo (4 Subjek PPG)** untuk langsung mencoba dashboard."
    )
    st.stop()

if data_source.startswith("Data Demo"):
    st.info(
        "Mode **Data Demo Sintetis** aktif (4 subjek PPG 5 menit dengan profil otonom berbeda). "
        "Untuk menganalisis data asli (`abiel-data.csv`, `op.csv`, `jeremia-data.csv`, `j.csv`), "
        "pilih **Upload CSV (Multi-Subjek)** di sidebar atau simpan file CSV ke folder `data/`."
    )


# =====================================================================
# EKSEKUSI PIPELINE HRV
# =====================================================================
signals_payload = tuple(
    (name, np.asarray(sig, dtype=np.float64).tobytes()) for name, sig in raw_signals.items()
)
results, proc_errors = cached_process_all(
    signals_payload,
    fs=float(fs),
    lowcut=float(lowcut),
    highcut=float(highcut),
    min_dist_sec=float(min_dist_sec),
    min_rr=float(min_rr),
    max_rr=float(max_rr),
    dev_thresh=float(dev_thresh),
)

for err_name, err_msg in proc_errors.items():
    st.warning(f"Subjek **{err_name}** dilewati: {err_msg}")

if not results:
    st.error("Tidak ada subjek yang berhasil diproses. Periksa format CSV atau parameter filter di sidebar.")
    st.stop()

# Susun DataFrame 24 fitur HRV
df_hrv = pd.DataFrame({name: res["features"] for name, res in results.items()})
df_hrv.insert(0, "Domain", DOMAIN_LABELS)

# KPI Ringkasan Global
avg_hr = float(np.mean([r["features"]["Mean HR (bpm)"] for r in results.values()]))
avg_sdnn = float(np.mean([r["features"]["SDNN (ms)"] for r in results.values()]))
avg_rmssd = float(np.mean([r["features"]["RMSSD (ms)"] for r in results.values()]))
avg_lfhf = float(np.nanmean([r["features"]["LF/HF Ratio"] for r in results.values()]))

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Subjek Dianalisis", f"{len(results)}")
k2.metric("Rata-rata HR", f"{avg_hr:.1f} bpm")
k3.metric("Rata-rata SDNN", f"{avg_sdnn:.1f} ms")
k4.metric("Rata-rata RMSSD", f"{avg_rmssd:.1f} ms")
k5.metric("Rata-rata LF/HF", f"{avg_lfhf:.2f}")


# =====================================================================
# TABS UTAMA
# =====================================================================
tab_summary, tab_dashboard, tab_abd, tab_method = st.tabs(
    [
        "📊 Ringkasan & 24 Fitur HRV",
        "📈 Dashboard per Subjek (5 Panel)",
        "⚖️ Autonomic Balance Diagram",
        "📘 Metodologi & Alur Algoritma",
    ]
)

# ---------------------------------------------------------------------
# TAB 1: RINGKASAN DETEKSI, PLOT VERIFIKASI, & TABEL 24 FITUR
# ---------------------------------------------------------------------
with tab_summary:
    st.subheader("1. Ringkasan Deteksi Puncak & Koreksi NN Interval")
    detect_rows = []
    for name, res in results.items():
        dur_min = len(res["raw"]) / fs / 60.0
        zone_label, _ = classify_autonomic_zone(res["features"]["LF (n.u.)"])
        detect_rows.append(
            {
                "Subjek": name,
                "Sampel": len(res["raw"]),
                "Durasi (menit)": round(dur_min, 2),
                "Peaks Terdeteksi": len(res["peaks"]),
                "NN Valid": len(res["nn_ms"]),
                "Outlier Dibuang": res["n_outliers"],
                "Mean HR (bpm)": round(res["features"]["Mean HR (bpm)"], 2),
                "Median NN (ms)": round(float(np.median(res["nn_ms"])), 1),
                "Zona Otonom (ABD)": zone_label,
            }
        )
    st.dataframe(pd.DataFrame(detect_rows), width="stretch", hide_index=True)

    st.subheader("2. Verifikasi Pre-processing & Deteksi Puncak")
    fig_verif = build_verification_figure(results, fs=float(fs), zoom_sec=float(zoom_sec))
    st.pyplot(fig_verif, width="stretch")
    st.download_button(
        "⬇️ Download Plot Verifikasi (PNG)",
        data=fig_to_png_bytes(fig_verif),
        file_name="verifikasi_peak_detection.png",
        mime="image/png",
    )
    plt.close(fig_verif)

    st.subheader("3. Tabel Ekstraksi 24 Fitur HRV")
    sample_extra = next(iter(results.values()))["extras"]
    st.caption(
        f"Segmen SDANN/SDNN Index: **{int(sample_extra['seg_len'])} detik** | "
        f"Lebar Bin Histogram TINN/HTI: **{sample_extra['hist_info']['bin_width']:.2f} ms** | "
        f"Frekuensi Sampling: **{fs:.1f} Hz**"
    )

    domain_filter = st.multiselect(
        "Filter Domain Fitur",
        options=["Time Domain", "Frequency Domain", "Non-Linear"],
        default=["Time Domain", "Frequency Domain", "Non-Linear"],
    )
    df_view = df_hrv[df_hrv["Domain"].isin(domain_filter)]
    num_cols = [c for c in df_view.columns if c != "Domain"]
    st.dataframe(
        df_view.style.format({c: "{:.4f}" for c in num_cols}),
        width="stretch",
        height=min(900, 42 * (len(df_view) + 2)),
    )

    st.download_button(
        "⬇️ Download Tabel 24 Fitur HRV (CSV)",
        data=df_hrv.to_csv().encode("utf-8"),
        file_name="hrv_24_features_summary.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------
# TAB 2: DASHBOARD 5 PANEL PER SUBJEK
# ---------------------------------------------------------------------
with tab_dashboard:
    st.subheader("Dashboard Segmentasi 5 Panel per Subjek")
    subject_names = list(results.keys())
    col_sel, col_all = st.columns([2, 1])
    selected_subject = col_sel.selectbox("Pilih Subjek", options=subject_names, index=0)
    show_all = col_all.checkbox("Tampilkan semua subjek sekaligus", value=False)

    targets = subject_names if show_all else [selected_subject]
    for name in targets:
        res = results[name]
        feats = res["features"]
        zone_label, zone_color = classify_autonomic_zone(feats["LF (n.u.)"])

        st.markdown(
            f"#### Subjek: {name} &nbsp; "
            f"<span class='zone-badge' style='background-color:{zone_color};'>{zone_label}</span>",
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Mean HR", f"{feats['Mean HR (bpm)']:.1f} bpm")
        m2.metric("SDNN", f"{feats['SDNN (ms)']:.1f} ms")
        m3.metric("RMSSD", f"{feats['RMSSD (ms)']:.1f} ms")
        m4.metric("pNN50", f"{feats['pNN50 (%)']:.1f}%")
        m5.metric("LF / HF", f"{feats['LF/HF Ratio']:.2f}")
        m6.metric("SD1 / SD2", f"{feats['SD1/SD2']:.2f}")

        fig_dash = build_subject_dashboard_figure(name, res, fs=float(fs), zoom_sec=float(zoom_sec))
        st.pyplot(fig_dash, width="stretch")
        st.download_button(
            f"⬇️ Download Dashboard {name} (PNG)",
            data=fig_to_png_bytes(fig_dash),
            file_name=f"hrv_dashboard_{name.lower().replace(' ', '_')}.png",
            mime="image/png",
            key=f"dl_dash_{name}",
        )
        plt.close(fig_dash)
        if show_all and name != targets[-1]:
            st.divider()


# ---------------------------------------------------------------------
# TAB 3: AUTONOMIC BALANCE DIAGRAM (ABD) & PERBANDINGAN
# ---------------------------------------------------------------------
with tab_abd:
    st.subheader("Autonomic Balance Diagram (ABD)")
    col_plot, col_info = st.columns([1.45, 1.0])

    with col_plot:
        fig_abd = build_abd_figure(results)
        st.pyplot(fig_abd, width="stretch")
        st.download_button(
            "⬇️ Download Autonomic Balance Diagram (PNG)",
            data=fig_to_png_bytes(fig_abd),
            file_name="autonomic_balance_diagram.png",
            mime="image/png",
        )
        plt.close(fig_abd)

    with col_info:
        st.markdown("#### Interpretasi Keseimbangan Otonom")
        abd_rows = []
        for name, res in results.items():
            f = res["features"]
            zone_label, _ = classify_autonomic_zone(f["LF (n.u.)"])
            abd_rows.append(
                {
                    "Subjek": name,
                    "LF (n.u.) %": round(f["LF (n.u.)"], 2),
                    "HF (n.u.) %": round(f["HF (n.u.)"], 2),
                    "LF/HF": round(f["LF/HF Ratio"], 2),
                    "Zona": zone_label,
                }
            )
        st.dataframe(pd.DataFrame(abd_rows), width="stretch", hide_index=True)

        st.markdown(
            """
            **Panduan Zona ABD:**
            - **LF < 40% (Parasimpatis / Relaks):** Aktivitas vagal tinggi, pemulihan baik, kondisi tenang.
            - **40% ≤ LF ≤ 65% (Seimbang):** Keseimbangan normal antara sistem saraf simpatis dan parasimpatis.
            - **LF > 65% (Simpatis / Arousal–Stres):** Dominasi simpatis, indikasi beban fisiologis, fokus tinggi, atau stres.
            """
        )

    st.subheader("Perbandingan Metrik Utama Antar Subjek")
    fig_bars = build_comparison_bars_figure(results)
    st.pyplot(fig_bars, width="stretch")
    plt.close(fig_bars)


# ---------------------------------------------------------------------
# TAB 4: METODOLOGI & ALUR ALGORITMA
# ---------------------------------------------------------------------
with tab_method:
    st.subheader("Alur Pemrosesan Sinyal & Ekstraksi Fitur (Manual Pure NumPy/Pandas)")
    st.markdown(
        """
        1. **Load & Konfigurasi Sinyal**
           - Membaca sinyal PPG/ECG dari file CSV (default kolom ke-2 sebagai amplitudo) dengan frekuensi sampling `FS` (default `50 Hz`).
        2. **Pre-processing (`bandpass_fft`)**
           - Pengurangan rata-rata (*zero-mean*) → `np.fft.rfft` → masking pita `LOWCUT – HIGHCUT` (`0.5–5.0 Hz` untuk PPG) → invers `np.fft.irfft` untuk membuang *baseline wander* dan noise frekuensi tinggi.
        3. **Deteksi Puncak Adaptif (`detect_peaks_adaptive`)**
           - Threshold adaptif: $\\text{Threshold}(t) = \\mu_{\\text{roll}}(t) + 0.35 \\cdot \\sigma_{\\text{roll}}(t)$ pada window 2 detik.
           - Pencarian *local maxima* dengan *refractory period* minimal `0.35 detik`.
        4. **Koreksi Artefak RR → NN Interval (`rr_to_nn`)**
           - Filter fisiologis (`300–2000 ms`) dan filter deviasi lokal (`≤ 25%` dari *rolling median* 11 detak).
        5. **Ekstraksi 24 Fitur HRV (`extract_hrv_features`)**
           - **Time Domain (13 fitur):** `SDNN`, `SDANN`, `SDNN Index`, `RMSSD`, `SDSD`, `NN50`, `pNN50`, `Mean HR`, `HTI`, `TINN` (least-squares triangular fitting), `CVNN`, `CVSD`, `Skewness`.
           - **Frequency Domain (8 fitur):** Resampling linear `4 Hz` → *global & per-segment linear detrending* → *Welch Periodogram* (Hann window, 50% overlap, `nfft = 1024`) → integrasi trapesium `TP`, `LF` (`0.04–0.15 Hz`), `HF` (`0.15–0.40 Hz`), `LF/HF`, `LF (n.u.)`, `HF (n.u.)`, `Peak Freq LF`, `Peak Freq HF`.
           - **Non-Linear / Poincaré (3 fitur):** `SD1`, `SD2`, dan `SD1/SD2`.
        """
    )

    with st.expander("Daftar Sumber Data yang Dimuat Saat Ini"):
        for item in load_info:
            st.markdown(f"- {item}")
