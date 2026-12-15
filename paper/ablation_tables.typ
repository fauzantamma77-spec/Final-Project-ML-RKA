#set page(paper: "a4", margin: (x: 15mm, y: 17mm))
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "id")
#set par(justify: false, leading: 0.58em)

#let (header, ..records) = csv("ablation_results.csv")
#let entries = records.map(record => header.zip(record).to-dict())
#let metrics = (
  ("accuracy", [Acc]),
  ("botnet_precision", [Precision]),
  ("botnet_recall", [Recall]),
  ("botnet_f1", [F1]),
  ("botnet_roc_auc", [ROC-AUC]),
  ("botnet_ap", [AP]),
  ("macro_f1", [Macro-F1]),
)

#let fixed(value, digits, signed: false) = {
  let scale = int(calc.pow(10, digits))
  let scaled = int(calc.round(calc.abs(value) * scale))
  let integer = int(calc.floor(scaled / scale))
  let tail = str(scaled - integer * scale)
  let sign = if value < 0 and scaled > 0 { "−" } else if signed and scaled > 0 { "+" } else { "" }
  sign + str(integer) + "." + "0" * (digits - tail.len()) + tail
}

#let result-table(rows) = {
  let best = metrics.map(((key, _)) => calc.max(..rows.map(row => calc.round(float(row.at(key)), digits: 4))))
  let cells = rows.map(row => {
    let name = if row.variant == "full" { strong(row.label) } else { row.label }
    let scores = metrics.enumerate().map(((i, (key, _))) => {
      let number = float(row.at(key))
      let format = fixed(number, 4)
      if calc.round(number, digits: 4) == best.at(i) { strong(format) } else { format }
    })
    (name, ..scores, fixed(float(row.delta_pp), 2, signed: true))
  }).flatten()
  table(
    columns: (2.85fr, 1fr, 1.05fr, 1fr, 1fr, 1.1fr, 1fr, 1.1fr, 1fr),
    align: (left, right, right, right, right, right, right, right, right),
    inset: (x: 4pt, y: 5pt),
    stroke: none,
    table.hline(y: 0, stroke: 0.85pt),
    table.header([*Varian*], ..metrics.map(((_, label)) => text(size: 9pt, weight: "bold", label)), [*Δ pp*]),
    table.hline(y: 1, stroke: 0.6pt),
    ..cells,
    table.hline(y: rows.len() + 1, stroke: 0.85pt),
  )
}

#let note = [
  #text(size: 9pt)[
    *Catatan.* Skor 0–1, rata-rata 3 seed dan dibulatkan ke empat desimal. Precision, Recall, F1, ROC-AUC, dan AP
    dihitung untuk kelas Botnet melawan kelas lain; Acc dan Macro-F1 mencakup tiga kelas.
    Δ pp adalah selisih Macro-F1 terhadap FULL. Nilai tertinggi pada tiap kolom metrik ditebalkan.
  ]
]

#let setup = [NCC-1 skenario 3 (budget terbatas), Random Forest 48 pohon, test stratified 15% (435.842 flow).]
#let full = entries.find(row => row.variant == "full")
#let family = entries.filter(row => row.panel == "kelompok")
#let features = entries.filter(row => row.panel == "fitur")
#let grid = entries.filter(row => row.panel == "grid").sorted(
  key: row => 1000 * float(row.ratio_bg) + int(row.mining_pct),
)

#text(size: 17pt, weight: "bold")[Studi ablasi Random Forest]

#setup

*Tabel 1.* Ablasi kelompok fitur dan kontrol

#result-table((full, ..family))

#note

#pagebreak()

*Tabel 2.* Ablasi satu fitur (leave-one-feature-out)

Referensi FULL memakai 22 fitur. Setiap varian memakai 21 fitur dan baris training identik dengan referensi; yang berubah hanya fitur yang diterima Random Forest.

#result-table((full, ..features))

#note

#pagebreak()

*Tabel 3.* Grid faktorial kuota background × porsi hard-negative mining

Semua varian memakai 22 fitur. Kuota background dinyatakan sebagai kelipatan jumlah Normal di training; persentase mining dihitung dari kuota background.

#result-table(grid)

#note
