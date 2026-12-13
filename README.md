# Peringatan Dini Longsor dan Rute Evakuasi Kota Kendari

Proyek ini membandingkan dua model klasifikasi (Decision Tree dan AdaBoost) untuk menentukan status peringatan longsor
(Aman, Waspada, Siaga, Awas), lalu mencari rute evakuasi terbaik dengan algoritma Uniform Cost Search (UCS).

## Urutan menjalankan

    pip install -r requirements.txt
    python 01_gabung_curah_hujan.py    # gabung data curah hujan bulanan -> data_clean/
    python 02_siapkan_dataset.py       # lereng + curah hujan + tutupan lahan -> dataset berlabel
    python 03_latih_model.py           # latih dan bandingkan Decision Tree vs AdaBoost -> models/
    python 04_rute_evakuasi.py         # rute evakuasi UCS untuk status Waspada, Siaga, Awas

## Data (folder `data_raw`)

- Kemiringan lereng (grid titik, Kota Kendari)
- Curah hujan bulanan Stasiun Meteorologi Maritim Kendari (WMO 97144): tabel BPS/BMKG (xls/xlsx),
  tabel dari gambar (sekunder), dan BMKG Data Online (Des 2024 - Nov 2026)
- Tahun yang tersedia: 2011, 2016, 2017, 2019-2026 (2012-2015 dan 2018 tidak tersedia)

## Metode singkat

1. Curah hujan bulanan dikelompokkan menurut kriteria BMKG (rendah, menengah, tinggi, sangat tinggi).
2. Tiap titik lereng dipasangkan dengan satu bulan curah hujan secara acak (15.000 titik).
3. Label status dibentuk dari skor terbobot: lereng 45%, curah hujan 35%, tutupan lahan 20%.
4. Model dievaluasi dengan data uji 20% dan validasi silang 5 lipatan.
5. UCS memberi penalti biaya pada ruas jalan berisiko tinggi saat status Siaga atau Awas.

## Keterbatasan (penting)

- **Tutupan lahan masih simulasi acak**, belum memakai peta tutupan lahan nyata.
- **Label dibuat dari rumus skor terbobot yang memakai fitur yang sama dengan input model.** Akurasi yang tinggi
  (mendekati 100%) menunjukkan model mampu mempelajari aturan penilaian tersebut, bukan memprediksi kejadian longsor
  yang sebenarnya. Validasi dengan data kejadian longsor nyata (BPBD/BNPB) merupakan pengembangan selanjutnya.
- Curah hujan berasal dari satu stasiun, sehingga tidak membedakan lokasi antar titik; yang membedakan adalah waktunya (bulan).
- Tingkat risiko tiap ruas jalan pada graf evakuasi ditentukan manual dan belum terhubung langsung dengan keluaran model.
- Status Siaga dan Awas menghasilkan rute yang sama pada konfigurasi penalti saat ini.