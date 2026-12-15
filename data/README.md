# Data eksperimen NCC-1

Data tidak disimpan di GitHub. Jalankan notebook dari root repo atau `notebooks/`; gunakan struktur yang sama saat bekerja di Colab.

## Parquet skenario 3

Minta salinan acuan `dataset_result.parquet` dari tim dan simpan di `data/dataset_result.parquet`. Tautan Kaggle yang dipakai dahulu tidak dapat diakses tanpa kredensial saat panduan ini ditulis. Gunakan file yang sama, bukan sekadar file dengan nama serupa.

- Jumlah baris: **2.905.611**.
- Target: `Label`; distribusi setelah pemetaan label: 2.836.846 Background, 2.000 Botnet, 66.765 Normal.
- SHA-256 acuan: `e16d118aa33fc947ed49ba58ee6a148588b05de58dfad28eef06a8b9b926024a`.

Dari root repo pada Linux/Colab:

```bash
echo 'e16d118aa33fc947ed49ba58ee6a148588b05de58dfad28eef06a8b9b926024a  data/dataset_result.parquet' | sha256sum -c -
```

Jika hash berbeda, gunakan salinan acuan sebelum membandingkan skor. Parquet yang diekspor ulang dapat memiliki hash berbeda walau isi datanya sama.

## Data mentah 13 skenario

Unduh `NCC_Bot_Group_Activity_Dataset_All.rar` dari [NCC-1, Mendeley Data versi 1](https://doi.org/10.17632/4vftxh97m8.1). Ekstrak isinya ke `data/ncc_data/`, pertahankan nama dan struktur subfolder skenario. Cek:

```bash
find data/ncc_data -type f -name dataset_result.binetflow | wc -l
```

Hasilnya harus `13`. Notebook RF + Hard-Negative Mining membaca berkas tersebut secara rekursif dalam urutan path, dengan acuan **15.506.345** flow. Jangan mencampur salinan atau urutan skenario yang berbeda: split berbasis posisi baris. Untuk studi ablasi dengan `ALL_SCENARIOS = True`, gunakan input yang sama. Model final soft voting memakai parquet skenario 3 dan tidak memerlukan arsip ini.

Untuk hanya membaca hasil acuan atau merender tabel ablasi dari snapshot, dataset tidak diperlukan.
