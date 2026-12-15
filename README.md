# Final Project ML RKA — Deteksi Botnet pada NCC-1

![Python 3.12.16](https://img.shields.io/badge/Python-3.12.16-3776AB?logo=python)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn)
[![Dataset NCC-1 v1](https://img.shields.io/badge/Dataset-NCC--1%20v1-236B8E)](https://doi.org/10.17632/4vftxh97m8.1)

Studi klasifikasi trafik **Background**, **Botnet**, dan **Normal**. Eksperimen menilai pengaruh balancing, tuning, dan ensemble tanpa menyeimbangkan data uji. Selain macro-F1, kami melaporkan precision, recall, F1, dan alarm palsu kelas Botnet agar performa kelas minoritas tidak tertutup oleh akurasi keseluruhan.

**Model final yang dipilih:** [Soft Voting RF-SMOTE + RF-RUS](notebooks/scenario_ensemble.ipynb). Kedua Random Forest menyumbang bobot sama (50:50); prediksi diambil dari kelas dengan rata-rata probabilitas tertinggi.

[Notebook](#peta-notebook) · [Reproduksi](#cara-mereproduksi) · [Hasil acuan](#hasil-acuan) · [Referensi](#referensi)

## Anggota — Kelompok 8

| No. | Nama | NRP |
|:---:|---|---|
| 1 | Pranaja Adyatma Budiman | 5054251009 |
| 2 | Muhammad Dzaky Haidar | 5054251039 |
| 3 | Muhammad Fasya Atthaya Rosyada | 5054251006 |
| 4 | Jonathan Joyo Wibowo | 5054251026 |
| 5 | Fauzan Tamma Harish Kunfaza | 5054251035 |

## Peta notebook

Setiap notebook mandiri: pilih eksperimen yang ingin diulang. Tidak perlu menjalankan notebook lain terlebih dahulu.

| Notebook | Eksperimen | Data | Hasil di `results/reproduced/` |
|---|---|---|---|
| [Soft Voting — model final](notebooks/scenario_ensemble.ipynb) | 10 fitur; rata-rata probabilitas RF-SMOTE dan RF-RUS | Skenario 3 | `ensemble/results.csv` dan grafik |
| [Baseline](notebooks/scenario_baseline.ipynb) | 7 classifier, 10 fitur, tanpa balancing | Skenario 3 | `baseline/` |
| [Balancing SMOTE](notebooks/scenario_balancing_smote.ipynb) | SMOTE pada train, lalu latih 7 classifier | Skenario 3 | `balancing_smote/`, `hasil_grafik_smote.zip` |
| [Balancing RUS](notebooks/scenario_balancing_rus.ipynb) | Random undersampling pada train, lalu latih 7 classifier | Skenario 3 | `balancing_rus/` |
| [Tuning RUS](notebooks/scenario_hyperparameter_tuning_rus.ipynb) | Optuna + CV stratified 3-fold; RUS di fold latih | Skenario 3 | `tuning_rus/` |
| [CUS + Stacking](notebooks/scenario_stacking.ipynb) | 7 model dasar, 120 kombinasi, Logistic Regression pada prediksi OOF | Skenario 3 | `ranking_validation.csv`, `tuning.csv`, `test_metrics.csv`, confusion matrix, dan `grafik_ppt.zip` |
| [RF + Hard-Negative Mining](notebooks/scenario_rf-hardneg.ipynb) | Eksperimen tambahan: 22 fitur, kuota Background 25× Normal, 50% hard negatives | Semua 13 skenario | `rf_hardneg/`: CSV metrik dan feature importance PNG/SVG |
| [Studi ablasi](notebooks/scenario_hardneg_ablation.ipynb) | 52 varian × 3 seed: fitur, kuota, dan mining | Skenario 3 secara default; 13 opsional | `ablasi_skenario3_scaled/` secara default |

**Arsip dan eksperimen tambahan.** Versi dari `main` disimpan terpisah: [baseline terjemahan](notebooks/archive/scenario_baseline_id.ipynb), [hard-negative v2](notebooks/archive/scenario_hardneg_v2.ipynb), [hard-negative v3](notebooks/archive/scenario_hardneg_v3.ipynb), dan [pencarian rasio hard-negative 70:30](notebooks/archive/scenario_hardneg_ratio_search_70_30.ipynb). Notebook arsip mempertahankan setup aslinya dan bukan bagian dari panduan reproduksi notebook utama di bawah.

Struktur repo: [`data/`](data/) untuk panduan input, [`notebooks/`](notebooks/) untuk eksperimen, [`results/stacking/`](results/stacking/) untuk snapshot hasil stacking, [`paper/`](paper/) untuk diagram dan tabel ablasi, dan [`tests/`](tests/) untuk pemeriksaan pipeline stacking. Data mentah dan hasil regenerasi tidak ikut di-push.

## Cara mereproduksi

### 1. Ambil repo dan siapkan data

```bash
git clone https://github.com/fauzantamma77-spec/Final-Project-ML-RKA.git
cd Final-Project-ML-RKA
```

- **Model final dan eksperimen skenario 3:** simpan parquet acuan sebagai `data/dataset_result.parquet` (2.905.611 baris). Ikuti [panduan data dan cek SHA-256](data/README.md). Stacking juga memeriksa hash secara otomatis.
- **Eksperimen hard-negative 13 skenario:** unduh arsip [NCC-1 versi 1](https://doi.org/10.17632/4vftxh97m8.1). Ekstrak ke `data/ncc_data/` dengan struktur folder asli sehingga terdapat tepat 13 berkas `dataset_result.binetflow`. Arsip ini tidak diperlukan untuk soft voting.

### 2. Jalankan di Jupyter lokal

Gunakan Python **3.12.16** dan [uv](https://docs.astral.sh/uv/getting-started/installation/). Jalankan dari root repo:

```bash
# Hanya diperlukan untuk notebook SMOTE dan soft voting.
uv run --no-project --python 3.12.16 --with-requirements requirements.txt \
  python -m nltk.downloader stopwords wordnet

uv run --no-project --python 3.12.16 --with-requirements requirements.txt \
  --with jupyterlab==4.7.0 jupyter lab
```

Buka notebook dari folder `notebooks/`, pilih kernel Python 3, lalu **Restart Kernel and Run All Cells**. Cek bahwa hasil keluar di folder pada tabel. Gunakan CPU; khususnya SMOTE memperbesar data latih, prediksi KNN baseline/SMOTE bisa lama, dan RF 13 skenario membutuhkan RAM serta ruang disk yang memadai.

### 3. Alternatif: Google Colab

1. Pilih runtime **CPU dengan Python 3.12**. Buka notebook dari tab GitHub Colab. Di sel sementara, klon repo dengan `!git clone https://github.com/fauzantamma77-spec/Final-Project-ML-RKA.git`.
2. Jalankan `%pip install -r /content/Final-Project-ML-RKA/requirements.txt` **sebelum** mengimpor NumPy, pandas, atau classifier. Setelah instalasi, **restart sesi** tanpa menghapus file runtime. Jika muncul error impor NumPy seperti `_center`, restart sesi setelah instalasi, bukan sekadar menjalankan ulang sel impor.
3. Unggah atau salin data yang dibutuhkan ke `/content/Final-Project-ML-RKA/data/` dengan nama dan struktur di atas. Untuk SMOTE atau soft voting, jalankan `!python -m nltk.downloader stopwords wordnet`.
4. Jalankan `%cd /content/Final-Project-ML-RKA` di sel sementara, lalu jalankan **sel eksperimen** dari atas tanpa mengulang instalasi. Unduh `results/reproduced/` sebelum sesi direset. Jika RAM Colab tidak cukup untuk 13 skenario, gunakan mesin lokal dengan RAM lebih besar.

### 4. Gunakan konfigurasi acuan dan cocokkan hasil

- **Soft voting (model final):** jalankan `scenario_ensemble.ipynb` dengan seed 42 dan split stratified **70:30**. SMOTE dan RUS hanya diterapkan pada train untuk membuat dua set latih. Cek baris `Voting (SMOTE-RF + RUS-RF)` di `results/reproduced/ensemble/results.csv`; test mempertahankan distribusi kelas asli.
- **Tuning RUS:** pertahankan `QUICK_TEST = False` dan `TIMEOUT = None`. Untuk run dari nol, mulai tanpa database di `results/reproduced/tuning_rus/` (pindahkan folder hasil lama bila ingin menyimpannya). `RESUME = True` melanjutkan study, bukan mengulang urutan trial run bersih. `QUICK_TEST = True` hanya untuk memeriksa alur, dengan dua trial per model.
- **Stacking:** pertahankan seed 42. Split awal 70:30; bagian train dipisah untuk tuning, OOF, dan validasi kombinasi. CUS menjaga semua botnet dan mengambil sampel kelas lain secara proporsional per protokol **hanya dari subset latih**. Logistic Regression belajar dari probabilitas OOF. Cek 127 baris kandidat (7 tunggal + 120 stack) terhadap [ranking validasi acuan](results/stacking/ranking_validation.csv); cek pemenang pada [`test_metrics.csv`](results/stacking/test_metrics.csv) dan `confusion_*.csv`. Pemilihan berdasarkan macro-F1 validasi, bukan test.
- **RF hard-negative:** pertahankan `RUN_VALIDATION_SEARCH = False`, `FINAL_BG_RATIO = 25`, `FINAL_HARD_FRAC = 0.50`, seed 42, dan split stratified **70/15/15**. Proxy LightGBM memberi skor P(Normal) pada kandidat Background dari train. Isi separuh kuota dengan skor tertinggi dan separuh sisanya secara acak; simpan semua Botnet dan Normal. Angka **30×** di catatan historis memakai split **70:30**, bukan konfigurasi acuan saat ini.
- **Ablasi:** untuk mereproduksi [snapshot tabel](paper/ablation_results.csv), gunakan `ALL_SCENARIOS = False` dan `ORIGINAL_BUDGET = False`. Bandingkan `tabel_ablasi.csv` yang dihasilkan, bukan skor model 13 skenario. Petunjuk merender tabel tiga garis ada di [`paper/README.md`](paper/README.md).

Tes cepat tanpa dataset asli:

```bash
uv run --no-project --python 3.12.16 --with-requirements requirements.txt \
  python -m unittest discover -s tests -p 'test_stacking.py'
```

Tes ini menggunakan parquet sintetis untuk memeriksa fitur, CUS, ranking kandidat, dan confusion matrix; bukan untuk mereproduksi skor penelitian.

## Hasil acuan

| Protokol | Model | Macro-F1 | Precision Botnet | Recall Botnet | F1 Botnet |
|---|---|---:|---:|---:|---:|
| NCC-1 skenario 3, test 30% | **Soft Voting RF-SMOTE + RF-RUS (model final)** | 91,06% | 82,76% | 100,00% | 90,57% |
| NCC-1 skenario 3, test 30% | RF-SMOTE (pembanding pada notebook soft voting) | 91,46% | 90,23% | 100,00% | 94,86% |
| NCC-1 skenario 3, test 30% | Random Forest + CUS | 89,13% | 67,95% | 100,00% | 80,92% |
| NCC-1 skenario 3, test 30% | Stack RF + LogReg + XGBoost + CatBoost | 90,55% | 70,75% | 100,00% | 82,87% |
| NCC-1 13 skenario, test 15% | Random Forest + Hard-Negative Mining | 94,74% | 98,75% | 99,65% | 99,20% |

Pada uji yang sama di notebook ensemble, **soft voting** meningkatkan akurasi dari **98,90% ke 99,09%** dan F1 Normal dari **80,10% ke 83,08%** dibanding RF-SMOTE. Recall Botnet tetap **100%**, tetapi RF-SMOTE unggul pada macro-F1 dan F1 Botnet. Soft voting adalah model final yang dilaporkan, bukan pemenang pada semua metrik.

Pada split CUS yang sama, stacking menurunkan alarm palsu dari **283 ke 248** dan tetap mendeteksi **600/600** botnet. Pada holdout 13 skenario, RF + Hard-Negative Mining mendeteksi **63.977 dari 64.200** botnet, dengan **810** alarm palsu. Kelas Normal masih lebih sulit: recall **82,28%**, dengan banyak flow Normal diprediksi sebagai Background.

**Batas perbandingan:** angka stacking dan hard-negative berasal dari cakupan data serta split yang berbeda; jangan gunakan selisihnya sebagai efek metode. Split dilakukan per baris, bukan per skenario atau waktu. RUS historis melakukan ordinal encoding sebelum split, dan model hard-negative utama membentuk kosakata `State` dari seluruh skenario. Hasil ini mengukur holdout per baris, bukan generalisasi ke skenario yang belum pernah dilihat. Durasi dan detail numerik dapat berbeda antar mesin atau versi runtime.

## Referensi

- Putra dkk., [*ZLPBotDetect: Enhanced BotNet Classification Using SMOTE and LightGBM*](https://doi.org/10.1109/IDAP68205.2025.11222184), IDAP 2025.
- [*NCC-1 Botnet Group Activity Dataset*, versi 1](https://doi.org/10.17632/4vftxh97m8.1), Mendeley Data.
- [Diagram alur dan materi penulisan](paper/README.md).
