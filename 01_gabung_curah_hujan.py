"""Tahap 1 - Gabungkan data curah hujan bulanan dari berbagai sumber di data_raw."""
import os, re
import numpy as np
import pandas as pd
from lokasi_data import cari

os.makedirs("data_clean", exist_ok=True)
BULAN = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "may": 5, "jun": 6, "jul": 7,
         "agu": 8, "aug": 8, "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}

def ke_angka(v):
    s = str(v).strip().replace(",", ".")
    if s.upper().startswith("TTU"):
        return 0.0, "trace"
    try:
        return float(s), ""
    except ValueError:
        return np.nan, "kosong"

def baca_tabel_bps(path, tahun, sumber, kualitas="A", kolom_hujan=1, kolom_hari=2):
    d = pd.read_excel(path, header=None)
    out = []
    for _, r in d.iterrows():
        nama = str(r.iloc[0]).lower()
        m = next((b for k, b in BULAN.items() if re.search(r"\b" + k, nama)), None)
        if m is None or len(nama) > 40:
            continue
        mm, cat = ke_angka(r.iloc[kolom_hujan])
        hh = pd.to_numeric(r.iloc[kolom_hari], errors="coerce") if len(r) > kolom_hari else np.nan
        out.append(dict(tahun=tahun, bulan=m, curah_hujan_mm=mm, hari_hujan=hh, sumber=sumber, kualitas=kualitas, catatan=cat))
    return out

baris = []
# file 2011: kolom 1 = hari hujan, kolom 2 = curah hujan (urutan terbalik)
baris += baca_tabel_bps(cari("curahhujan", "2011", ext=".xls"), 2011, "BPS/BMKG (xls 2011)", kolom_hujan=2, kolom_hari=1)
for y in (2016, 2017, 2019, 2020):
    baris += baca_tabel_bps(cari("curahhujan", str(y), ext=".xls"), y, f"BPS/BMKG (xls {y})")

# 2021 (Excel BPS, format satu baris)
d21 = pd.read_excel(cari("curahhujan", "2021", ext=".xlsx"), header=None)
vals21 = pd.to_numeric(d21.iloc[4, 1:13], errors="coerce").values
for m, v in enumerate(vals21, 1):
    baris.append(dict(tahun=2021, bulan=m, curah_hujan_mm=v, hari_hujan=np.nan, sumber="BPS (xlsx 2021)", kualitas="A", catatan=""))

# tabel dari gambar (sekunder)
gam = pd.read_csv(cari("curahhujan", "gambar", ext=".csv"))
gam_rows = [dict(tahun=r.tahun, bulan=r.bulan, curah_hujan_mm=r.curah_hujan_mm, hari_hujan=np.nan,
                 sumber="Tabel gambar (sekunder, kutipan BMKG/BPS)", kualitas="B", catatan="") for r in gam.itertuples()]

# BMKG Data Online (Des 2024 - Nov 2026)
xls = pd.ExcelFile(cari("dataiklimbulanan", ext=".xlsx"))
sheet = next(n for n in xls.sheet_names if "97144" in n)
raw_r = pd.read_excel(xls, sheet_name=sheet, header=None)
bm = raw_r.iloc[:, [0, 1]].copy()
bm.columns = ["Periode", "rainfall_mm"]
bm["Periode"] = bm["Periode"].astype(str).str.strip().str[:7]
bm = bm[bm["Periode"].str.fullmatch(r"\d{4}-\d{2}")].copy()
bm["rainfall_mm"] = pd.to_numeric(bm["rainfall_mm"], errors="coerce")
bm_rows = []
for r in bm.itertuples():
    t, b = map(int, r.Periode.split("-"))
    cat = "nol_perlu_dicek" if r.rainfall_mm == 0 else ""
    bm_rows.append(dict(tahun=t, bulan=b, curah_hujan_mm=r.rainfall_mm, hari_hujan=np.nan, sumber="BMKG Data Online (WMO 97144)", kualitas="C", catatan=cat))

semua = pd.DataFrame(baris + gam_rows + bm_rows)

# satu nilai per bulan: prioritas C (BMKG online) > A (tabel xls/xlsx) > B (gambar)
prio = {"C": 0, "A": 1, "B": 2}
semua["_p"] = semua["kualitas"].map(prio)
final = (semua.sort_values(["tahun", "bulan", "_p"]).groupby(["tahun", "bulan"], as_index=False).first()
         .drop(columns="_p"))
final["periode"] = final["tahun"].astype(str) + "-" + final["bulan"].astype(int).astype(str).str.zfill(2)
final = final[["periode", "tahun", "bulan", "curah_hujan_mm", "hari_hujan", "sumber", "kualitas", "catatan"]]
final.to_csv("data_clean/curah_hujan_bulanan_gabungan.csv", index=False)

# laporan konflik antar sumber (selisih > 0,5 mm)
pv = semua.pivot_table(index=["tahun", "bulan"], columns="kualitas", values="curah_hujan_mm", aggfunc="first")
konf = []
for (t, b), r in pv.iterrows():
    nil = r.dropna()
    if len(nil) > 1 and nil.max() - nil.min() > 0.5:
        konf.append(dict(tahun=t, bulan=b, **{f"sumber_{k}": v for k, v in nil.items()}, selisih=round(nil.max() - nil.min(), 2)))
pd.DataFrame(konf).to_csv("data_clean/laporan_konflik_sumber.csv", index=False)

print(f"Bulan terisi: {len(final)} | tahun: {sorted(final.tahun.unique())}")
print("\nTotal tahunan (mm) dan jumlah bulan:")
print(final.groupby("tahun").agg(total_mm=("curah_hujan_mm", "sum"), n_bulan=("bulan", "count")).round(1).to_string())
print("\nKonflik antar sumber:")
print(pd.DataFrame(konf).to_string(index=False) if konf else "tidak ada")