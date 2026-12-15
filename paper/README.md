# Materi paper

- [Diagram alur penelitian](figures/alurkerja.png).
- Paper acuan: [ZLPBotDetect: Enhanced BotNet Classification Using SMOTE and LightGBM](https://doi.org/10.1109/IDAP68205.2025.11222184), IDAP 2025.
- Angka hasil yang digunakan dalam penulisan tersedia di [CSV acuan](../results/stacking/).

PDF referensi disimpan lokal di `references/` dan tidak disertakan di GitHub.

## Tabel studi ablasi

`ablation_tables.typ` membaca `ablation_results.csv`, snapshot dari
`tabel_ablasi.csv` yang diekspor notebook `scenario_hardneg_ablation.ipynb`.
Untuk merender tabel serif tiga garis dari root repo:

```bash
typst compile paper/ablation_tables.typ
```

Snapshot ini memakai **NCC-1 skenario 3 dengan budget terbatas**, bukan
hasil replikasi model referensi pada 13 skenario.
