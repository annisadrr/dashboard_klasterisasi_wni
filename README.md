# Dashboard Klaster Negara Tujuan Menetap WNI (Streamlit)
Dashboard membaca CSV hasil notebook (tidak melatih model).
- `app.py` : aplikasi Streamlit
- `data/klaster_semua_K.csv` : proporsi dan label klaster K = 2-10
- `data/metrik_K.csv` : SSE, Silhouette, ukuran klaster per K
Jalankan lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`.
Deploy: unggah isi folder ini ke repositori GitHub publik, lalu buat app di share.streamlit.io (Main file path: app.py).
