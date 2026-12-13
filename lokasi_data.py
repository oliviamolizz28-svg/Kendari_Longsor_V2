"""Pencari berkas di data_raw: mencari ke semua subfolder dan tidak peka terhadap spasi, garis bawah, atau huruf besar-kecil."""
import os, re

def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def _semua(folder="data_raw"):
    for akar, _, berkas in os.walk(folder):
        for b in berkas:
            yield os.path.join(akar, b)

def cari(*kata, ext=None, nama_persis=None, folder="data_raw", wajib=True):
    hasil = []
    for p in _semua(folder):
        stem, e = os.path.splitext(os.path.basename(p))
        if ext and e.lower() != ext.lower():
            continue
        n = _norm(stem)
        if nama_persis is not None and n != _norm(nama_persis):
            continue
        if all(_norm(k) in n for k in kata):
            hasil.append(p)
    if not hasil:
        if wajib:
            daftar = "\n  ".join(sorted(_semua(folder))) or "(folder kosong)"
            raise FileNotFoundError(f"Berkas dengan kata {kata} (ekstensi {ext}) tidak ditemukan di '{folder}'.\nIsi folder:\n  {daftar}")
        return None
    return sorted(hasil, key=lambda p: len(os.path.basename(p)))[0]