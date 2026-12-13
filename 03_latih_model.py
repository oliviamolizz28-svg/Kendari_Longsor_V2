"""Tahap 3 - Latih dan bandingkan Decision Tree vs AdaBoost."""
import os, time, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data_clean/dataset_longsor_kendari.csv")
FITUR = ["slope_rank", "slope_pct", "ch_rank", "ch_mm", "tutupan_lahan_kode"]
NAMA_KELAS = ["Aman", "Waspada", "Siaga", "Awas"]
X, y = df[FITUR], df["kelas_peringatan"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

def buat_dt():
    return DecisionTreeClassifier(criterion="gini", max_depth=8, random_state=42)
def buat_ab():
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=4, random_state=42),
                              n_estimators=100, learning_rate=0.8, random_state=42)

hasil, prediksi, model = [], {}, {}
for nama, fab in [("Decision Tree", buat_dt), ("AdaBoost", buat_ab)]:
    m = fab(); t0 = time.time(); m.fit(X_tr, y_tr); waktu = time.time() - t0
    p = m.predict(X_te); model[nama] = m; prediksi[nama] = p
    hasil.append({
        "Model": nama,
        "Akurasi (%)": round(accuracy_score(y_te, p)*100, 2),
        "Presisi (%)": round(precision_score(y_te, p, average="weighted", zero_division=0)*100, 2),
        "Recall (%)": round(recall_score(y_te, p, average="weighted", zero_division=0)*100, 2),
        "F1-Score (%)": round(f1_score(y_te, p, average="weighted", zero_division=0)*100, 2),
        "F1 makro (%)": round(f1_score(y_te, p, average="macro", zero_division=0)*100, 2),
        "Recall Awas (%)": round(recall_score(y_te, p, labels=[3], average="macro", zero_division=0)*100, 2),
        "Waktu Latih (detik)": round(waktu, 4)})

# validasi silang 5 lipatan (pemeriksaan tambahan)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for r, (nama, fab) in zip(hasil, [("Decision Tree", buat_dt), ("AdaBoost", buat_ab)]):
    sk = cross_val_score(fab(), X, y, cv=skf, scoring="f1_weighted")
    r["CV F1 rata-rata (%)"] = round(sk.mean()*100, 2)
    r["CV F1 std (%)"] = round(sk.std()*100, 2)

res = pd.DataFrame(hasil)
res.to_csv("models/perbandingan_model.csv", index=False)
print("=== HASIL EVALUASI (DATA UJI 20%) ===")
print(res.T.to_string(header=False))

for nama in model:
    print(f"\n--- {nama}: classification report ---")
    print(classification_report(y_te, prediksi[nama], target_names=NAMA_KELAS, digits=4, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y_te, prediksi[nama], labels=[0, 1, 2, 3]),
                      index=[f"asli_{k}" for k in NAMA_KELAS], columns=[f"pred_{k}" for k in NAMA_KELAS])
    print(cm)
    cm.to_csv(f"models/confusion_{nama.replace(' ', '_').lower()}.csv")

imp = pd.DataFrame({n: m.feature_importances_ for n, m in model.items()}, index=FITUR).round(4)
imp.to_csv("models/kepentingan_fitur.csv")
print("\n=== KEPENTINGAN FITUR ===\n", imp)

joblib.dump(model["Decision Tree"], "models/decision_tree_longsor.joblib")
joblib.dump(model["AdaBoost"], "models/adaboost_longsor.joblib")