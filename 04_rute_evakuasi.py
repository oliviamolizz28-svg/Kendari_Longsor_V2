"""Tahap 4 - Jalankan UCS dari semua simpul asal untuk semua status peringatan."""
import os
import pandas as pd
from ucs_helper import NODES_KENDARI, TITIK_EVAKUASI, uniform_cost_search

os.makedirs("models", exist_ok=True)
pendek = lambda n: n.split(" (")[0]
asal = [n for n in NODES_KENDARI if n not in TITIK_EVAKUASI]
baris = []
for o in asal:
    for st in ["Waspada", "Siaga", "Awas"]:
        r = uniform_cost_search(o, TITIK_EVAKUASI, st)
        baris.append({"Asal": pendek(o), "Status": st, "Tujuan": pendek(r["tujuan"]),
                      "Jarak (km)": r["total_jarak_km"], "Waktu (menit)": r["estimasi_waktu_menit"],
                      "Biaya UCS": r["total_biaya_ucs"], "Ruas tinggi": r["risiko_ruas"].count("tinggi"),
                      "Rute": " > ".join(pendek(n) for n in r["rute"])})
df = pd.DataFrame(baris)
df.to_csv("models/hasil_rute_ucs.csv", index=False)
print(df.drop(columns="Rute").to_string(index=False))

for o, g in df.groupby("Asal"):
    if g["Rute"].nunique() > 1:
        w = g[g.Status == "Waspada"].iloc[0]; s = g[g.Status == "Awas"].iloc[0]
        print(f"\nRute berubah: {o}: {w['Jarak (km)']} km -> {s['Jarak (km)']} km (+{s['Jarak (km)']-w['Jarak (km)']:.1f} km)")