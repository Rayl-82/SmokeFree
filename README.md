# SmokeFree

Klasifikasi aktivitas merokok dari gambar menggunakan **MobileNetV2** (transfer
learning ImageNet). Seluruh proses machine learning ada di **notebook**, sedangkan
antarmuka web ada di **`app.py`** (Streamlit satu halaman).

## Struktur

```text
app.py                      aplikasi Streamlit, self-contained (tanpa modul src/)
notebooks/smokefree.ipynb   SEMUA proses: inspeksi → training → evaluasi → demo
models/smokefree_model.keras
results/                    grafik accuracy/loss, confusion matrix, classification report
dataset/                    data mentah (TIDAK di-commit, .gitignore)
requirements.txt
runtime.txt
README.md
```

## Dataset

Dataset Kaggle `sujaykapadnis/smoking`, sudah ada di `dataset/`:

```text
Training/    716 gambar (358 Smoking, 358 NotSmoking)
Validation/  180 gambar (90 Smoking, 90 NotSmoking)
Testing/     224 gambar (112 Smoking, 112 NotSmoking)
```

Label ground truth diambil dari prefix nama file (`smoking_` = 1,
`notsmoking_` = 0). `Testing/` hanya dipakai saat evaluasi.

## Jalankan lokal

Butuh Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install jupyter             # hanya untuk membuka notebook
```

1. Buka dan jalankan semua cell:

```bash
jupyter notebook notebooks/smokefree.ipynb
```

   Notebook otomatis memakai kernel **Python 3.13 (SmokeFree)**. Notebook akan
   membuat `models/smokefree_model.keras` dan mengisi folder `results/`.

2. Jalankan web:

```bash
streamlit run app.py
```

Buka `http://localhost:8501`, pilih **Deteksi** di sidebar, unggah JPG/PNG.
Halaman akan menampilkan gambar asli dan hasil berdampingan, beserta label,
confidence, dan probabilitas kedua kelas.

> Web tidak pernah melakukan training saat runtime. Jika model belum ada,
> aplikasi menampilkan pesan untuk menjalankan notebook terlebih dahulu.

## Batasan

Model melakukan klasifikasi **seluruh gambar** menjadi Smoking / NotSmoking.
Model tidak mendeteksi per orang, tidak melokalisasi rokok, dan tidak memproses video.
Performa dapat turun pada gambar di luar distribusi dataset.
