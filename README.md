# Prediksi Harga Saham IDX30

**Judul tugas akhir**

Prediksi Harga Saham Indonesia IDX30 Menggunakan Algoritma LSTM-Attention dengan Variabel Makroekonomi Eksternal FSI, EPU, dan GPR

**Penulis**

Khairan Dwieza Ansari, Fakultas Informatika, Telkom University

Penelitian tugas akhir ini memprediksi harga penutupan 25 saham Indonesia. Penelitian membandingkan tiga model pada tiga horizon perdagangan, mengevaluasi nilai tambah lima indikator eksternal terhadap akurasi prediksi, dan menggunakan SHAP untuk melihat bagaimana model memanfaatkan indikator tersebut.

## Rancangan penelitian

- **Pemilihan sampel.** Daftar konstituen IDX30 yang berlaku dari November 2024 hingga Januari 2025 menjadi dasar pemilihan saham. Setelah pemeriksaan cakupan riwayat harga dan kualitas data, penelitian menggunakan 25 saham sebagai sampel tetap. Data OHLCV harian berasal dari Yahoo Finance. [Panduan data](data/README.md) memuat sumber, nama berkas, dan susunan arsip.
- **Target dan horizon.** Targetnya adalah harga penutupan aktual tanpa penyesuaian pada 1, 5, atau 10 sesi perdagangan setelah sesi terakhir pada masukan. Model menghasilkan prediksi langsung untuk setiap horizon dengan panjang jendela historis yang dipilih secara terpisah.
- **Skenario.** Skenario A menggunakan Open, High, Low, Close, dan Volume. Skenario B menambahkan OFR FSI, EPU harian Amerika Serikat, serta tiga seri GPR harian yang mencakup indeks agregat, tindakan geopolitik, dan ancaman geopolitik.
- **Model.** Penelitian menggunakan XGBoost, LSTM konvensional, dan LSTM dengan mekanisme Attention temporal. Satu model terlatih digunakan untuk seluruh saham pada setiap kombinasi algoritma, skenario, dan horizon. Hasil utama XGBoost menggunakan *early stopping* saat validasi dan regularisasi eksplisit (ES-Reg). Konfigurasi Original dan ES-only digunakan dalam analisis sensitivitas.
- **Pembagian kronologis.** Periode latih Januari 2015–Desember 2022 memuat lima *fold* validasi dengan jendela latih yang diperluas. Periode uji berlangsung dari Januari 2023 hingga Desember 2024. Parameter normalisasi dihitung per saham berdasarkan data latih yang relevan. Audit kualitas memastikan target menggunakan harga penutupan yang teramati. Audit jendela masukan memeriksa batas *fold* dan sesi asal prediksi.
- **Optimasi.** Optuna dengan TPE menjalankan 20 *trial* selesai pada setiap studi utama untuk meminimalkan rata-rata RMSE validasi pada skala normalisasi. Prosedur validasi digunakan untuk menentukan jumlah *epoch* pada model neural dan jumlah ronde *boosting* pada XGBoost. Arsip membedakan konfigurasi terpilih dari kandidat tambahan XGBoost.

## Hasil penelitian

Pada horizon 1, 5, dan 10 sesi, data uji penuh mencakup masing-masing 11.900, 11.800, dan 11.675 pasangan saham–sesi per konfigurasi. Tabel berikut memuat RMSE terendah pada data uji penuh untuk setiap horizon.

| Horizon | Konfigurasi | RMSE (Rp) |
|---|---|---:|
| 1 sesi | LSTM-Attention, Skenario B | 171,32 |
| 5 sesi | LSTM, Skenario A | 340,80 |
| 10 sesi | LSTM, Skenario B | 493,46 |

Perbandingan antarhorizon menggunakan 467 sesi asal prediksi yang sama untuk setiap saham. Dengan 25 saham, jumlahnya 11.675 pasangan per konfigurasi. Persentase negatif menunjukkan bahwa RMSE Skenario B lebih rendah daripada Skenario A.

| Model | 1 sesi | 5 sesi | 10 sesi |
|---|---:|---:|---:|
| XGBoost ES-Reg | +1,45% | −0,26% | +0,95% |
| LSTM | +43,50% | +8,01% | −2,52% |
| LSTM-Attention | −12,63% | −4,95% | −1,96% |

Pada LSTM-Attention untuk horizon satu sesi, RMSE gabungan turun meskipun hanya lima saham mengalami penurunan RMSE. [RMSE dan SSE per saham](results/tables/comparison/stock_rmse_and_sse.csv) memperlihatkan kontribusi perubahan jumlah kuadrat kesalahan tiap saham terhadap hasil gabungan. Lihat juga [metrik tahunan dan per saham](results/tables/), [hasil validasi dan hyperparameter](results/tables/optimization/), serta [diagnostik XGBoost dan generalisasi](results/tables/diagnostics/).

### Uji statistik berpasangan

Untuk setiap kombinasi model dan horizon, selisih kuadrat kesalahan prediksi antara Skenario A dan B dirata-ratakan atas seluruh saham pada setiap sesi asal yang sama. Uji DM-type dua arah menggunakan estimasi varians jangka panjang Newey–West dengan bobot Bartlett. *Bandwidth* utama untuk ketiga horizon berturut-turut adalah 5, 5, dan 9. Koreksi Holm diterapkan pada sembilan perbandingan dengan taraf signifikansi 5%.

Pada pengujian utama, rata-rata kuadrat kesalahan Skenario B lebih rendah secara signifikan untuk LSTM-Attention pada horizon satu dan lima sesi. Kesalahan Skenario B lebih tinggi secara signifikan untuk XGBoost pada horizon satu sesi dan untuk LSTM pada horizon satu dan lima sesi. Pada horizon sepuluh sesi, seluruh nilai *p* setelah koreksi Holm melebihi 0,05. [Hasil uji utama](results/tables/statistics/main_dm_hac_holm.csv) · [Analisis sensitivitas bandwidth](results/tables/statistics/bandwidth_sensitivity.csv)

### Analisis SHAP

Arsip memuat hasil dari 50 jendela uji per konfigurasi, dengan satu jendela untuk setiap pasangan saham dan tahun target. XGBoost menggunakan TreeExplainer, sedangkan kedua model neural menggunakan KernelExplainer. Atribusi bertanda pada setiap *lag* dijumlahkan per fitur dalam satu jendela. Nilai absolut hasil penjumlahan kemudian dirata-ratakan di seluruh jendela sampel.

Pada LSTM-Attention Skenario B, porsi lima indikator eksternal terhadap total atribusi absolut masing-masing sebesar 7,94%, 6,90%, dan 4,38% pada ketiga horizon. SHAP menjelaskan penggunaan fitur dalam model terlatih. Nilai tambah fitur terhadap akurasi dinilai melalui perbandingan Skenario A dan B. [Ringkasan atribusi fitur](results/tables/shap/attribution_summary.csv) · [Porsi OHLCV dan indikator eksternal](results/tables/shap/ohlcv_external_shares.csv)

## Panduan reproduksibilitas

| Notebook | Fungsi |
|---|---|
| [01 Pengumpulan data](notebooks/01_data_collection.ipynb) | Mengunduh snapshot harga tanpa penyesuaian, mengarsipkan data eksternal yang digunakan, dan menyusun panel awal. |
| [02 Kualitas data](notebooks/02_data_quality.ipynb) | Mengaudit sesi perdagangan dan OHLCV, menerapkan karantina hasil peninjauan, dan mengarsipkan versi tetap panel kandidat akhir. |
| [03 Analisis eksploratif](notebooks/03_exploratory_data_analysis.ipynb) | Mendeskripsikan panel akhir, tren harga dan indikator, serta korelasi antarprediktor pada sesi yang sama. |
| [04 Model horizon satu sesi](notebooks/04_one_session_models.ipynb) | Membentuk jendela masukan, mengoptimasi hyperparameter dengan Optuna pada lima *fold*, serta menjalankan pelatihan akhir, prediksi, dan SHAP untuk horizon satu sesi. |
| [05 Model multihorizon](notebooks/05_multi_horizon_models.ipynb) | Memanfaatkan arsip eksperimen satu sesi dan mengimplementasikan eksperimen lima dan sepuluh sesi. |
| [06 Diagnostik XGBoost Original](notebooks/06_xgboost_original_diagnostics.ipynb) | Menjalankan diagnostik berbasis arsip dan menyediakan kode pembentuk kurva validasi XGBoost dengan jumlah ronde tetap. |
| [07 Early stopping dan regularisasi XGBoost](notebooks/07_xgboost_early_stopping_regularization.ipynb) | Mengimplementasikan ES-only dan ES-Reg serta menyimpan metrik, prediksi, dan SHAP untuk konfigurasi kandidat. |
| [08 Evaluasi akhir](notebooks/08_final_evaluation.ipynb) | Menggabungkan 18 konfigurasi utama, mengaudit jumlah jendela, mengevaluasi sampel penuh dan sampel bersama, serta merangkum kesalahan per saham, hasil tahunan, dan SHAP. |
| [09 Audit prediksi dan perbandingan skenario](notebooks/09_prediction_audit_and_scenarios.ipynb) | Memverifikasi checksum, menjalankan kembali inferensi, memeriksa pengaruh perubahan data setelah sesi asal, serta menyusun bukti perbandingan A/B dan hasil per saham. |
| [10 Uji statistik](notebooks/10_statistical_testing.ipynb) | Mengimplementasikan uji DM-type HAC berpasangan, koreksi Holm, dan analisis sensitivitas *bandwidth*. Notebook ini juga menyusun bukti sekuens dan ringkasan SHAP. |

Untuk meninjau temuan, gunakan keluaran notebook yang sudah tersimpan dan folder [hasil](results/). [Daftar sumber gambar](results/figure-provenance.csv) menautkan setiap gambar laporan ke kode pembentuk atau ilustrasi aslinya. [Indeks tabel laporan](results/report-tables.csv) dan [daftar sumber tabel](results/table-provenance.csv) menghubungkan tabel di Bab IV dengan CSV tersimpan dan jalur arsipnya. Rujukan sel pembentuk gambar menggunakan ID sel notebook.

### Penyiapan lingkungan lokal

Gunakan Python 3.13.4 pada platform yang menyediakan paket TensorFlow dan XGBoost yang kompatibel. Eksperimen dijalankan pada macOS dan notebook arsip menggunakan mekanisme penguncian berkas POSIX.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Di VS Code, pilih lingkungan virtual tersebut sebagai kernel Jupyter. Untuk membuka notebook di peramban, pasang JupyterLab dengan `python -m pip install jupyterlab`, lalu jalankan `jupyter lab` dari folder utama repositori. JupyterLab digunakan sebagai antarmuka untuk membuka notebook dan dikelola terpisah dari dependensi eksperimen.

Secara bawaan, notebook membaca dan menulis artefak di folder `local/` yang dikecualikan dari Git. Gunakan variabel lingkungan `IDX30_ARTIFACT_ROOT` untuk menunjuk salinan arsip di lokasi lain. [Panduan data](data/README.md) memuat jalur, checksum, dan artefak yang diperlukan.

- **Meninjau hasil dan menghasilkan grafik.** Gunakan tabel dan gambar yang tersedia. Skrip di `src/` menghasilkan grafik laporan dari ringkasan arsip. Perintah `python src/plot_metrics.py` menyimpan grafik ke `local/rendered_figures/`. Grafik SHAP bertanda memerlukan atribusi bertanda yang disimpan dalam arsip lokal.
- **Menjalankan kembali evaluasi asli.** Siapkan snapshot dan artefak eksperimen yang tersimpan. Notebook 03 menggunakan snapshot panel tetap. Notebook 08 dan 09 menggunakan model atau prediksi tersimpan. Notebook 10 mendokumentasikan dan dapat mereproduksi analisis statistik dari prediksi yang telah diaudit.
- **Mereplikasi eksperimen.** Urutan replikasi terpisah adalah 01 → 02 → 04 → 05 → 06 → 07 → 08 → 09 → 10. Notebook 03 dapat dijalankan setelah notebook 04 mengarsipkan salinan data masukan. Sel pelatihan dan atribusi pada notebook 04–07 menjalankan perhitungan ketika keluarannya belum tersedia. Gunakan salinan kerja arsip untuk eksekusi yang menulis keluaran. Simpan prediksi asli untuk verifikasi hasil tugas akhir.

## Ruang lingkup dan keterbatasan

Analisis menggunakan satu kelompok tetap konstituen IDX30 dan satu periode uji kronologis. Seri eksternal diselaraskan berdasarkan tanggal observasi, dengan pengisian maju sesuai prosedur pada masing-masing seri. Waktu publikasi historis, zona waktu, dan versi data yang tersedia pada saat prediksi hanya dapat diverifikasi sebagian. Protokol kandidat XGBoost dikembangkan setelah hasil konfigurasi Original diketahui. Karena itu, perbandingan pada periode uji 2023–2024 yang sama diperlakukan sebagai analisis sensitivitas. Temuan pengujian dan SHAP berlaku pada model, sampel, dan horizon yang diuji.

Kode dan hasil olahan disediakan untuk peninjauan tugas akhir. Penggunaan ulang atau distribusi ulang kode penelitian memerlukan izin penulis. Data dan pustaka pihak ketiga mengikuti ketentuan masing-masing sumber. [Panduan data](data/README.md)

## Referensi utama

- Hochreiter dan Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- Bahdanau, Cho, dan Bengio (2015), [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473).
- Chen dan Guestrin (2016), [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Monin (2019), [The OFR Financial Stress Index](https://doi.org/10.3390/risks7010025). Baker, Bloom, dan Davis (2016), [Measuring Economic Policy Uncertainty](https://doi.org/10.1093/qje/qjw024). Caldara dan Iacoviello (2022), [Measuring Geopolitical Risk](https://doi.org/10.1257/aer.20191823).
- Lundberg dan Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Diebold dan Mariano (1995), [Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599). Newey dan West (1987), [HAC Covariance Matrix](https://doi.org/10.2307/1913610). Holm (1979), [Sequential Multiple Testing](https://doi.org/10.2307/4615733).
- Qu, Timmermann, dan Zhu (2024), [Comparing Forecasting Performance with Panel Data](https://doi.org/10.1016/j.ijforecast.2023.08.001).
