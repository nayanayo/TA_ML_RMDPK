# Prediksi Harga Rumah di Depok

Aplikasi web (Streamlit) yang memprediksi harga rumah di Depok dari spesifikasi dan kecamatan.
Model machine learning (Random Forest hasil tuning) dilatih dari data listing rumah di Depok (Kaggle).

## Fitur
- Form input: kecamatan, luas tanah, luas bangunan, kamar tidur, kamar mandi, garasi
- Estimasi harga, kisaran wajar, dan perbandingan harga antar kecamatan

## Struktur
- `app.py` : aplikasi Streamlit (User Interface)
- `model_harga_rumah.pkl` : model hasil training (sudah termasuk preprocessing)
- `train_model.py` : melatih ulang model (butuh `Cleaned-2_Final_Rumah.csv` dan `best_params.json`)
- `requirements.txt` : daftar library

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data
Dataset: https://www.kaggle.com/datasets/dimasmaulanaputra/data-harga-rumah-di-depok
