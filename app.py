import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Harga Rumah Depok", page_icon="🏠", layout="centered")

MODEL_PATH = "model_harga_rumah.pkl"
KECAMATAN = ["Beji", "Bojongsari", "Cilodong", "Cimanggis", "Cinere", "Cipayung",
             "Limo", "Pancoran Mas", "Sawangan", "Sukmajaya", "Tapos"]
MARGIN = 0.14  # median % error model (ganti sesuai hasil evaluasi di Colab)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def rupiah(x: float) -> str:
    return f"Rp {x:,.0f}".replace(",", ".")


def singkat(x: float) -> str:
    if x >= 1e9:
        return f"Rp {x / 1e9:.2f} M".replace(".", ",")
    return f"Rp {x / 1e6:,.0f} Jt".replace(",", ".")


st.title("🏠 Prediksi Harga Rumah di Depok")
st.caption("Estimasi harga rumah berdasarkan spesifikasi dan kecamatan. "
           "Model: Random Forest, dilatih dari data listing rumah di Depok.")

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"File model `{MODEL_PATH}` tidak ditemukan. Taruh file hasil download dari Google Colab "
             "di folder yang sama dengan `app.py`.")
    st.stop()

with st.form("form_rumah"):
    kecamatan = st.selectbox("Kecamatan", KECAMATAN, index=KECAMATAN.index("Cinere"))
    c1, c2 = st.columns(2)
    luas_tanah = c1.number_input("Luas Tanah (m²)", min_value=20, max_value=2000, value=90, step=1)
    luas_bangunan = c2.number_input("Luas Bangunan (m²)", min_value=20, max_value=2000, value=80, step=1)
    c3, c4, c5 = st.columns(3)
    kamar_tidur = c3.number_input("Kamar Tidur", min_value=1, max_value=10, value=3, step=1)
    kamar_mandi = c4.number_input("Kamar Mandi", min_value=1, max_value=10, value=2, step=1)
    garasi = c5.number_input("Garasi (mobil)", min_value=0, max_value=5, value=1, step=1)
    submit = st.form_submit_button("Prediksi Harga", type="primary", use_container_width=True)

if submit:
    data = pd.DataFrame([{
        "Kamar Tidur": kamar_tidur, "Kamar Mandi": kamar_mandi, "Garasi": garasi,
        "Luas Tanah": luas_tanah, "Luas Bangunan": luas_bangunan, "Kecamatan": kecamatan,
    }])
    harga = float(model.predict(data)[0])

    st.subheader("Hasil Estimasi")
    st.metric("Perkiraan harga", rupiah(harga))
    st.write(f"Kisaran wajar: **{singkat(harga * (1 - MARGIN))} – {singkat(harga * (1 + MARGIN))}** "
             f"(±{MARGIN:.0%}, berdasarkan median error model)")

    # Bandingkan dengan kecamatan lain untuk spesifikasi yang sama
    banding = pd.concat([data.assign(Kecamatan=k) for k in KECAMATAN], ignore_index=True)
    banding["Estimasi (Miliar Rp)"] = model.predict(banding) / 1e9
    chart = banding.set_index("Kecamatan")["Estimasi (Miliar Rp)"].sort_values(ascending=False)
    st.subheader("Kalau spesifikasi sama di kecamatan lain")
    st.bar_chart(chart)

    st.info("Ini hanya estimasi dari model machine learning. Harga sebenarnya dipengaruhi faktor lain "
            "seperti kondisi bangunan, akses jalan, dan legalitas.")
