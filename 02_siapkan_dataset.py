"""Tahap 2 - Siapkan dataset: lereng + curah hujan bulanan (hasil Tahap 1) + tutupan lahan -> dataset berlabel."""
import os
import numpy as np
import pandas as pd
from lokasi_data import cari

os.makedirs("data_clean", exist_ok=True)
RANDOM_STATE = 42
N_SAMPEL = 15000

# ---------------- 1. Kemiringan lereng
df_slope = pd.read_csv(cari("kemiringan", "lereng", ext=".csv"))
slope_order_map = {1: 1, 2: 2, 3: 3, 5: 4, 4: 5}      # grid_code -> peringkat 1..5
df_slope["slope_rank"] = df_slope["grid_code"].map(slope_order_map)
df_slope["slope_pct"] = df_slope["slope_rank"].map({1: 4.0, 2: 11.5, 3: 20.0, 4: 35.0, 5: 52.0})

def utm51s_to_latlon(easting, northing):
    a, e, e1sq, k0 = 6378137.0, 0.0818191908426215, 0.00673949674227643, 0.9996
    x, y = easting - 500000.0, northing - 10000000.0
    mu = (y / k0) / (a * (1 - e**2/4 - 3*e**4/64 - 5*e**6/256))
    e1 = (1 - np.sqrt(1 - e**2)) / (1 + np.sqrt(1 - e**2))
    fp = (mu + (3*e1/2 - 27*e1**3/32) * np.sin(2*mu) + (21*e1**2/16 - 55*e1**4/32) * np.sin(4*mu)
          + (151*e1**3/96) * np.sin(6*mu) + (1097*e1**4/512) * np.sin(8*mu))
    C1, T1 = e1sq*np.cos(fp)**2, np.tan(fp)**2
    R1 = a*(1-e**2)/(1-e**2*np.sin(fp)**2)**1.5
    N1 = a/np.sqrt(1-e**2*np.sin(fp)**2)
    D = x/(N1*k0)
    Q1 = N1*np.tan(fp)/R1
    Q3 = (5+3*T1+10*C1-4*C1**2-9*e1sq)*D**4/24
    Q4 = (61+90*T1+298*C1+45*T1**2-3*C1**2-252*e1sq)*D**6/720
    lat = np.degrees(fp - Q1*(D**2/2 - Q3 + Q4))
    Q6 = (1+2*T1+C1)*D**3/6
    Q7 = (5-2*C1+28*T1-3*C1**2+8*e1sq+24*T1**2)*D**5/120
    lon = 123.0 + np.degrees((D - Q6 + Q7)/np.cos(fp))
    return lat, lon

df_slope["latitude"], df_slope["longitude"] = utm51s_to_latlon(df_slope["X"].values, df_slope["Y"].values)
df_slope = df_slope.dropna(subset=["slope_rank"]).reset_index(drop=True)
print(f"Titik lereng: {len(df_slope):,}")

# ---------------- 2. Curah hujan bulanan (hasil Tahap 1)
ch = pd.read_csv("data_clean/curah_hujan_bulanan_gabungan.csv")
ch = ch.dropna(subset=["curah_hujan_mm"]).reset_index(drop=True)
print(f"Data curah hujan bulanan: {len(ch)} bulan")

# kelas hujan bulanan (kriteria BMKG): 1 rendah <100, 2 menengah 100-300, 3 tinggi 300-500, 4 sangat tinggi >500
ch["ch_rank"] = np.select([ch["curah_hujan_mm"] < 100, ch["curah_hujan_mm"] < 300, ch["curah_hujan_mm"] < 500],
                          [1, 2, 3], default=4)

# ---------------- 3. Dataset pemodelan
rng = np.random.RandomState(RANDOM_STATE)
d = df_slope.sample(n=N_SAMPEL, random_state=RANDOM_STATE).reset_index(drop=True)
d = d[["pointid", "latitude", "longitude", "slope_rank", "slope_pct"]].copy()

pilih = rng.randint(0, len(ch), size=len(d))          # tiap titik dipasangkan dengan satu bulan acak
d["tahun"] = ch["tahun"].values[pilih]
d["bulan"] = ch["bulan"].values[pilih]
d["ch_mm"] = ch["curah_hujan_mm"].values[pilih]
d["ch_rank"] = ch["ch_rank"].values[pilih]

# Tutupan lahan: SIMULASI (belum ada peta tutupan lahan). Ganti dengan data nyata bila tersedia.
lc = np.where(d["slope_rank"] >= 4,
              rng.choice([1, 2, 3, 5], size=len(d), p=[0.35, 0.30, 0.20, 0.15]),
              rng.choice([2, 3, 4, 5], size=len(d), p=[0.20, 0.25, 0.40, 0.15]))
d["tutupan_lahan_kode"] = lc

# ---------------- 4. Label: skor terbobot
s = (d["slope_rank"] - 1) / 4.0
r = (d["ch_rank"] - 1) / 3.0
l = (d["tutupan_lahan_kode"] - 1) / 4.0
d["skor_risiko"] = np.round(0.45*s + 0.35*r + 0.20*l, 4)
d["kelas_peringatan"] = np.select(
    [d["skor_risiko"] < 0.35, d["skor_risiko"] < 0.55, d["skor_risiko"] < 0.72], [0, 1, 2], default=3)
d["status_peringatan"] = d["kelas_peringatan"].map({0: "Aman", 1: "Waspada", 2: "Siaga", 3: "Awas"})

d.to_csv("data_clean/dataset_longsor_kendari.csv", index=False)
print("\n=== SELESAI ===")
print(f"Dataset pemodelan: {len(d):,} baris")
print(d["status_peringatan"].value_counts().reindex(["Aman", "Waspada", "Siaga", "Awas"]))