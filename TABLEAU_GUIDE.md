# Panduan Dashboard Tableau Public — Payment Analytics & Fraud Detection

Dashboard interaktif versi publik dapat diakses langsung melalui link berikut:
- 🌐 **Live Tableau Public Dashboard:** [Payment Analytics & Fraud Detection Dashboard](https://public.tableau.com/app/profile/azhar.zuhro/viz/PaymentAnalyticsFraudDetectionDashboard/aymentAnalyticsFraudDetectionDashboard)

---

## 📂 Dataset Agregasi Tableau (`data/tableau/`)

Seluruh dataset yang digunakan di Tableau Public diekspor otomatis dari pipeline analytics (`src/export_tableau.py` & `src/cluster.py`) ke folder `data/tableau/`:

1. **`channel_location_risk.csv`** — Risiko fraud berdasarkan tipe terminal (`EDC_MOBILE`, `EDC_STATIC`, `ONLINE_PG`, `QRIS_DYNAMIC`, `QRIS_STATIC`), kategori merchant, dan kota.
2. **`hourly_fraud_risk.csv`** — Siklus risiko fraud per jam (`0`–`23` WIB) berdasarkan tipe transaksi (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`).
3. **`merchant_segments.csv`** — Hasil clustering K-Means (4 segmen perilaku) & proyeksi 2D PCA untuk 1.500 merchant.

---

## 📊 Struktur Executive Dashboard

Dashboard dirancang dengan **Fixed Size** agar tampilan konsisten di berbagai resolusi layar:

1. **4 KPI Summary Cards (Header)**
   - **Total Volume (IDR)**, **Fraud Loss (IDR)**, **Overall Fraud Rate (%)** (`SUM(fraud_cases) / SUM(total_transactions)`), dan **Total Transactions**.
2. **Chart 1 — Terminal Risk Heatmap**
   - Memetakan rata-rata Fraud Rate (%) berdasarkan `Terminal Type` vs `Merchant Category`, dilengkapi angka persentase di setiap sel.
   - *Insight*: `ONLINE_PG` dan `EDC_MOBILE` memiliki risiko fraud ~5x lebih tinggi dibandingkan kanal statis/QRIS.
3. **Chart 2 — City Volume & Fraud Loss**
   - Bar chart volume settlement per kota (diurutkan menurun) dengan gradasi warna berdasarkan total `Fraud Loss (IDR)`.
4. **Chart 3 — 24h Nocturnal Fraud Trend**
   - Line chart tingkat fraud per jam (`Fixed Axis: 0–23 WIB`) yang dipisahkan berdasarkan `Transaction Type` lengkap dengan color legend.
   - *Insight*: Lonjakan tajam anomali fraud terjadi pada jam nokturnal (`01:00–06:00 WIB`).
5. **Chart 4 — Merchant Behavioral Clusters (2D PCA)**
   - Scatter plot 4 klaster merchant hasil K-Means (`High-Volume Enterprise Retailers`, `Mobile POS & High-Velocity Merchants`, `Night-Active Hospitality & Entertainment`, `Standard Everyday Retail Merchants`) untuk strategi mitigasi risiko dan retensi.

---

## 🔄 Cara Re-generate Dataset CSV

Jika ingin memperbarui data sebelum diunggah ulang ke Tableau Public Web Authoring:
```bash
python3 src/export_tableau.py
python3 src/cluster.py
```
Lalu hubungkan ulang file CSV di folder `data/tableau/` melalui [Tableau Public Web Authoring](https://public.tableau.com/).
