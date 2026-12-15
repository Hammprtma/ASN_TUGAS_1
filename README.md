# HRV Analysis Dashboard — FP ASN Kelompok 1

Aplikasi web **Streamlit** untuk analisis **Heart Rate Variability (HRV)** dari sinyal PPG/ECG, diadaptasi langsung dari notebook `FP ASN KELOMPOK 1.ipynb`. Seluruh pipeline pemrosesan sinyal dan ekstraksi **24 fitur HRV** diimplementasikan secara manual menggunakan **Pure NumPy & Pandas**.

## Fitur Utama
- **Pre-processing Manual (FFT Bandpass):** Menghilangkan *baseline wander* dan noise frekuensi tinggi (`0.5–5.0 Hz` untuk PPG, atau `0.5–15.0 Hz` untuk ECG).
- **Deteksi Puncak Adaptif & Koreksi NN Interval:** Threshold adaptif (`rolling mean + 0.35 * rolling std`) + *refractory period* + filter batas fisiologis (`300–2000 ms`) dan deviasi median lokal (`25%`).
- **Ekstraksi 24 Fitur HRV Lengkap:**
  - **Time Domain (13):** SDNN, SDANN, SDNN Index, RMSSD, SDSD, NN50, pNN50, Mean HR, HTI, TINN, CVNN, CVSD, Skewness.
  - **Frequency Domain (8):** Welch PSD manual (`4 Hz` resampling + linear detrending + Hann window), TP, LF, HF, LF/HF Ratio, LF (n.u.), HF (n.u.), Peak Freq LF & HF.
  - **Non-Linear (3):** Poincaré `SD1`, `SD2`, `SD1/SD2`.
- **Dashboard 5 Panel per Subjek:** Tachogram, Sinyal Terfilter & Puncak, Histogram & TINN, Spektrum PSD Welch, dan Poincaré Plot (beserta tombol unduh PNG & CSV).
- **Autonomic Balance Diagram (ABD):** Pemetaan perbandingan keseimbangan simpatis vs parasimpatis antar subjek.
- **Fleksibel Sumber Data:** Mendukung upload multi-CSV, auto-load dari folder `data/`, serta mode **Data Demo Sintetis (4 Subjek PPG)**.

## Struktur Folder
```text
.
├── .streamlit/
│   └── config.toml
├── data/
│   └── .gitkeep          # Taruh file CSV (abiel-data.csv, op.csv, dll.) di sini jika ingin auto-load
├── app.py                # Aplikasi Streamlit utama
├── hrv_core.py           # Modul DSP & ekstraksi 24 fitur HRV (Pure NumPy/Pandas)
├── FP ASN KELOMPOK 1.ipynb
├── requirements.txt
└── README.md
```

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push repository ini ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/) → klik **New app**.
3. Pilih repository, branch (`main`), dan main file path: `app.py`.
4. Klik **Deploy**.
