"""Aplikasi Streamlit - Peringatan Dini Longsor dan Rute Evakuasi Kota Kendari.

Jalankan lokal:  streamlit run app.py
Syarat: folder models/ (hasil 03_latih_model.py) dan data_clean/ ada di samping file ini.
"""
import os

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ucs_helper import NODES_KENDARI, TITIK_EVAKUASI, uniform_cost_search

st.set_page_config(page_title="Peringatan Dini Longsor Kendari", page_icon="⛰️", layout="wide")

FITUR = ["slope_rank", "slope_pct", "ch_rank", "ch_mm", "tutupan_lahan_kode"]
KELAS = ["Aman", "Waspada", "Siaga", "Awas"]
WARNA = {"Aman": "🟢", "Waspada": "🟡", "Siaga": "🟠", "Awas": "🔴"}
SLOPE_PCT = {1: 4.0, 2: 11.5, 3: 20.0, 4: 35.0, 5: 52.0}   # sama dengan 02_siapkan_dataset.py


def pendek(nama):
    return nama.split(" (")[0]


def kelas_hujan(mm):
    """Kriteria BMKG yang dipakai di 02_siapkan_dataset.py."""
    if mm < 100:
        return 1, "rendah"
    if mm < 300:
        return 2, "menengah"
    if mm < 500:
        return 3, "tinggi"
    return 4, "sangat tinggi"


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    """Muat model dari models/. Jika gagal (mis. beda versi scikit-learn), latih ulang
    dengan pengaturan yang sama seperti 03_latih_model.py dari data_clean/."""
    try:
        model = {
            "Decision Tree": joblib.load("models/decision_tree_longsor.joblib"),
            "AdaBoost": joblib.load("models/adaboost_longsor.joblib"),
        }
        return model, "Model dimuat dari folder models/."
    except Exception:
        df = pd.read_csv("data_clean/dataset_longsor_kendari.csv")
        X, y = df[FITUR], df["kelas_peringatan"]
        X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
        dt = DecisionTreeClassifier(criterion="gini", max_depth=8, random_state=42).fit(X_tr, y_tr)
        ab = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=4, random_state=42),
            n_estimators=100, learning_rate=0.8, random_state=42,
        ).fit(X_tr, y_tr)
        return {"Decision Tree": dt, "AdaBoost": ab}, "Model dilatih ulang dari data_clean/ (file model tidak cocok dengan versi pustaka)."


model, info_model = muat_model()

st.title("⛰️ Peringatan Dini Longsor dan Rute Evakuasi Kota Kendari")
st.caption(
    "Prototipe akademik: perbandingan Decision Tree vs AdaBoost untuk status peringatan, "
    "dan Uniform Cost Search (UCS) untuk rute evakuasi."
)

tab1, tab2, tab3 = st.tabs(["1. Prediksi status", "2. Rute evakuasi (UCS)", "3. Hasil dan keterbatasan"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.subheader("Prediksi status peringatan")
    k1, k2, k3 = st.columns(3)
    with k1:
        ch_mm = st.number_input("Curah hujan bulanan (mm)", min_value=0.0, max_value=1500.0, value=250.0, step=10.0)
        ch_rank, nama_hujan = kelas_hujan(ch_mm)
        st.caption(f"Kelas hujan BMKG: **{nama_hujan}** (kelas {ch_rank})")
    with k2:
        slope_rank = st.selectbox(
            "Kelas kemiringan lereng",
            options=[1, 2, 3, 4, 5],
            index=2,
            format_func=lambda r: f"Kelas {r} (sekitar {SLOPE_PCT[r]:g}%)",
        )
    with k3:
        tutupan = st.selectbox(
            "Kode tutupan lahan",
            options=[1, 2, 3, 4, 5],
            index=2,
            help="Tutupan lahan pada proyek ini masih simulasi acak, belum peta tutupan lahan nyata.",
        )
        st.caption("Catatan: tutupan lahan masih simulasi.")

    X = pd.DataFrame([{
        "slope_rank": slope_rank,
        "slope_pct": SLOPE_PCT[slope_rank],
        "ch_rank": ch_rank,
        "ch_mm": ch_mm,
        "tutupan_lahan_kode": tutupan,
    }])[FITUR]

    kolom = st.columns(2)
    for kol, (nama, m) in zip(kolom, model.items()):
        with kol:
            kelas = int(m.predict(X)[0])
            st.metric(nama, f"{WARNA[KELAS[kelas]]} {KELAS[kelas]}")
            proba = pd.Series(m.predict_proba(X)[0], index=[KELAS[int(c)] for c in m.classes_])
            st.bar_chart(proba.reindex(KELAS).fillna(0.0), height=180)
    st.caption(info_model)

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Rute evakuasi terbaik (Uniform Cost Search)")
    asal_list = [n for n in NODES_KENDARI if n not in TITIK_EVAKUASI]
    c1, c2 = st.columns(2)
    asal = c1.selectbox("Lokasi asal", asal_list, format_func=pendek)
    status = c2.selectbox("Status peringatan", ["Waspada", "Siaga", "Awas"])

    r = uniform_cost_search(asal, TITIK_EVAKUASI, status)
    if r is None:
        st.error("Rute tidak ditemukan.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tujuan", pendek(r["tujuan"]))
        m2.metric("Jarak", f"{r['total_jarak_km']} km")
        m3.metric("Estimasi waktu", f"{r['estimasi_waktu_menit']} menit")
        m4.metric("Ruas risiko tinggi", r["risiko_ruas"].count("tinggi"))

        st.markdown("**Rute:** " + " → ".join(pendek(n) for n in r["rute"]))

        peta = pd.DataFrame(
            [{"lat": NODES_KENDARI[n][0], "lon": NODES_KENDARI[n][1]} for n in r["rute"]]
        )
        st.map(peta, zoom=12)

        st.markdown("**Perbandingan antar status dari lokasi asal yang sama**")
        baris = []
        for st_ in ["Waspada", "Siaga", "Awas"]:
            x = uniform_cost_search(asal, TITIK_EVAKUASI, st_)
            baris.append({
                "Status": st_,
                "Tujuan": pendek(x["tujuan"]),
                "Jarak (km)": x["total_jarak_km"],
                "Waktu (menit)": x["estimasi_waktu_menit"],
                "Ruas tinggi": x["risiko_ruas"].count("tinggi"),
                "Rute": " > ".join(pendek(n) for n in x["rute"]),
            })
        st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
    st.caption(
        "Tingkat risiko tiap ruas jalan ditentukan manual dan belum terhubung langsung dengan keluaran model. "
        "Asumsi kecepatan 30 km/jam."
    )

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Hasil evaluasi model")
    if os.path.exists("models/perbandingan_model.csv"):
        st.dataframe(pd.read_csv("models/perbandingan_model.csv"), hide_index=True, width="stretch")
    else:
        st.info("Jalankan 03_latih_model.py untuk menghasilkan tabel perbandingan model.")
    if os.path.exists("models/kepentingan_fitur.csv"):
        st.markdown("**Kepentingan fitur**")
        st.dataframe(pd.read_csv("models/kepentingan_fitur.csv", index_col=0), width="stretch")

    st.subheader("Keterbatasan (penting)")
    st.markdown(
        """
- **Tutupan lahan masih simulasi acak**, belum memakai peta tutupan lahan nyata.
- **Label dibuat dari rumus skor terbobot** (lereng 45%, curah hujan 35%, tutupan lahan 20%) yang memakai
  fitur yang sama dengan input model. Akurasi mendekati 100% menunjukkan model mampu mempelajari aturan penilaian
  tersebut, **bukan** memprediksi kejadian longsor yang sebenarnya. Validasi dengan data kejadian longsor nyata
  (BPBD/BNPB) merupakan pengembangan selanjutnya.
- Curah hujan berasal dari satu stasiun (WMO 97144) dan dipasangkan ke titik lereng secara acak per bulan,
  sehingga tidak membedakan lokasi antar titik.
- Data curah hujan mencakup 131 bulan (2011, 2016-2017, 2019-2026); tahun 2012-2015 dan 2018 belum tersedia.
- Tingkat risiko tiap ruas jalan pada graf evakuasi ditentukan manual.
- Status Siaga dan Awas menghasilkan rute yang sama pada konfigurasi penalti saat ini.
        """
    )
