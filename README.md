# BikeShare Analytics — Bike Sharing Demand Prediction

Aplikasi Streamlit untuk analisis dan prediksi jumlah penyewaan sepeda per jam menggunakan dataset Bike Sharing Demand.

## Fitur
- Dashboard ringkasan dataset
- Exploratory Data Analysis (EDA)
- Preprocessing dan audit data
- Perbandingan Linear Regression, Random Forest Regressor, dan Gradient Boosting Regressor
- Evaluasi MAE, RMSE, dan R²
- Simulasi prediksi jumlah penyewaan
- Upload dataset CSV

## Dataset
Letakkan `train.csv` di dalam folder `data/`. Dataset minimal harus memiliki kolom:
`datetime, season, holiday, workingday, weather, temp, atemp, humidity, windspeed, count`.

Kolom `casual` dan `registered` tidak dipakai sebagai fitur karena keduanya merupakan komponen pembentuk target `count`.

## Menjalankan secara lokal
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install library:
```bash
pip install -r requirements.txt
```

Jalankan:
```bash
streamlit run app.py
```

## Deployment ke Streamlit Community Cloud
1. Upload seluruh isi folder proyek ke repository GitHub.
2. Buka https://share.streamlit.io/ dan login menggunakan GitHub.
3. Pilih **Create app**.
4. Pilih repository, branch `main`, dan file utama `app.py`.
5. Klik **Deploy** dan tunggu proses build selesai.

Pastikan `requirements.txt` dan folder `data/` ikut terunggah ke GitHub.
