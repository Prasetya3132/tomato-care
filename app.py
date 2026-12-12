import os
import urllib.request
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input

# ==================================================
# 1. KONFIGURASI
# ==================================================

st.set_page_config(
    page_title="Tomato Care | Smart Detection",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. DESAIN WEBSITE
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: #F5F8F3;
}

[data-testid="stSidebar"] {
    background: #123D2B;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #123D2B, #328657);
    padding: 48px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 44px;
    font-weight: 800;
    color: white;
}

.hero p {
    color: #E3F2E7;
    font-size: 16px;
}

.section-title {
    color: #174B32;
    font-size: 27px;
    font-weight: 700;
    margin: 20px 0;
}

.info-card {
    background: white;
    border: 1px solid #E0EBDD;
    padding: 25px;
    border-radius: 17px;
    min-height: 155px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #24633F;
    font-size: 19px;
}

.info-card p {
    color: #657568;
    font-size: 14px;
}

.result-card {
    background: #E4F3E8;
    border-left: 6px solid #25814B;
    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
}

.result-card h2 {
    color: #174B32;
}

.result-card h1 {
    color: #207344;
    font-size: 42px;
}

.stButton > button {
    background: #247447;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 20px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #165B35;
    color: white;
}

.stFileUploader {
    background: white;
    padding: 15px;
    border-radius: 14px;
    border: 1px dashed #9ABCA2;
}

.footer {
    text-align: center;
    color: #819084;
    padding: 25px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. DATA KELAS PENYAKIT
# ==================================================

CLASS_NAMES = [
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "mosaic_virus",
    "septoria_leaf_spot",
    "spotted_spider_mite",
    "target_spot",
    "yellow_leaf_curl"
]

DISEASE_INFO = {
    "bacterial_spot": {
        "name": "Bacterial Spot",
        "description": "Penyakit bercak bakteri yang menyebabkan munculnya bercak pada daun tomat.",
        "solution": "Gunakan bibit sehat, jaga kebersihan area tanam, hindari penyiraman yang membasahi daun, dan buang bagian tanaman yang terinfeksi."
    },
    "early_blight": {
        "name": "Early Blight",
        "description": "Penyakit jamur yang menyebabkan bercak cokelat pada daun.",
        "solution": "Buang daun yang terinfeksi, jaga sirkulasi udara, dan hindari kelembapan berlebihan."
    },
    "healthy": {
        "name": "Healthy",
        "description": "Daun tomat terdeteksi sehat berdasarkan prediksi model.",
        "solution": "Pertahankan perawatan tanaman, penyiraman teratur, dan pemantauan kondisi daun."
    },
    "late_blight": {
        "name": "Late Blight",
        "description": "Penyakit yang dapat menyebabkan kerusakan pada daun dan bagian tanaman lainnya.",
        "solution": "Pisahkan tanaman yang dicurigai terinfeksi, buang bagian yang sakit, dan konsultasikan pengendalian dengan petugas pertanian."
    },
    "leaf_mold": {
        "name": "Leaf Mold",
        "description": "Penyakit jamur yang sering berkembang pada kondisi lingkungan lembap.",
        "solution": "Tingkatkan sirkulasi udara, kurangi kelembapan berlebih, dan hindari penyiraman langsung ke daun."
    },
    "mosaic_virus": {
        "name": "Mosaic Virus",
        "description": "Infeksi virus yang dapat menyebabkan perubahan pola warna pada daun.",
        "solution": "Gunakan bibit sehat, bersihkan peralatan, dan kendalikan serangga pembawa virus."
    },
    "septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": "Penyakit jamur yang menimbulkan bercak kecil pada daun.",
        "solution": "Buang daun yang terinfeksi, jaga kebersihan lahan, dan hindari kelembapan berlebihan."
    },
    "spotted_spider_mite": {
        "name": "Spotted Spider Mite",
        "description": "Serangan tungau yang dapat menyebabkan perubahan warna dan kerusakan daun.",
        "solution": "Periksa bagian bawah daun, pantau populasi tungau, dan konsultasikan pengendalian yang sesuai."
    },
    "target_spot": {
        "name": "Target Spot",
        "description": "Penyakit jamur yang menyebabkan bercak berbentuk lingkaran pada daun.",
        "solution": "Buang daun yang terinfeksi, jaga jarak tanam, dan tingkatkan sirkulasi udara."
    },
    "yellow_leaf_curl": {
        "name": "Yellow Leaf Curl",
        "description": "Penyakit virus yang dapat menyebabkan daun menguning dan menggulung.",
        "solution": "Gunakan bibit sehat, pantau kutu kebul, dan pisahkan tanaman yang menunjukkan gejala."
    }
}

# ==================================================
# ==================================================
# 4. LOAD MODEL VGG16
# ==================================================

MODEL_URL = "https://huggingface.co/Prasetya3132/tomato-care-model/resolve/main/best_model.keras"
MODEL_PATH = "best_model.keras"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()
# ==================================================
# 5. NAVIGASI SIDEBAR
# ==================================================

def go_to_detection():
    st.session_state["menu"] = "Deteksi Penyakit"

with st.sidebar:
    st.markdown("# 🍅 TOMATO CARE")
    st.caption("SMART AGRICULTURE SYSTEM")

    st.divider()

    menu = st.radio(
        "MENU UTAMA",
        [
            "Beranda",
            "Deteksi Penyakit",
            "Informasi Penyakit",
            "Tentang Aplikasi"
        ],
        key="menu"
    )

    st.divider()

    st.markdown("### 🤖 AI TECHNOLOGY")
    st.caption("VGG16 - Deep Learning")
    st.caption("10 Kategori Klasifikasi")
    st.caption("Tomato Disease Detection")

    st.divider()

    st.caption("TOMATO CARE © 2026")

# ==================================================
# 6. HALAMAN BERANDA
# ==================================================

if menu == "Beranda":

    st.markdown("""
    <div class="hero">
        <h1>🍅 TOMATO CARE</h1>
        <h3>Smart Tomato Disease Detection</h3>
        <p>
        Sistem identifikasi penyakit daun tomat menggunakan
        teknologi Artificial Intelligence dan Deep Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Selamat Datang!</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Tomato Care merupakan aplikasi berbasis web yang "
        "membantu mengidentifikasi kondisi daun tomat melalui "
        "gambar menggunakan model VGG16."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 Deteksi AI</h3>
            <p>Analisis gambar daun tomat secara otomatis menggunakan Deep Learning.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🌿 10 Kategori</h3>
            <p>Mengidentifikasi 10 kategori kondisi dan penyakit daun tomat.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Hasil Prediksi</h3>
            <p>Menampilkan hasil klasifikasi beserta tingkat keyakinan model.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Mulai Pemeriksaan")

    st.write(
        "Unggah gambar daun tomat dan dapatkan hasil "
        "prediksi dari sistem."
    )

    st.button(
        "🔍 Mulai Deteksi Penyakit",
        on_click=go_to_detection
    )

# ==================================================
# 7. HALAMAN DETEKSI
# ==================================================

elif menu == "Deteksi Penyakit":

    st.markdown(
        '<div class="section-title">🔍 Deteksi Penyakit Daun Tomat</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Silakan unggah foto daun tomat untuk dianalisis "
        "oleh sistem kecerdasan buatan."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar daun tomat",
        type=["jpg", "jpeg", "png"],
        key="tomato_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Preview Gambar")

            # UKURAN FOTO DIPERKECIL
            st.image(
                image,
                caption="Preview Daun Tomat",
                width=280
            )

        with col2:
            st.markdown("### Informasi Gambar")

            st.write(f"**Nama file:** {uploaded_file.name}")
            st.write(
                f"**Resolusi:** {image.width} × {image.height}"
            )
            st.write("**Format:** RGB")

            st.info(
                "Pastikan gambar daun terlihat jelas "
                "agar proses klasifikasi dapat dilakukan."
            )

        if st.button("🔍 DETEKSI PENYAKIT SEKARANG"):

            with st.spinner("AI sedang menganalisis gambar..."):

                resized_image = image.resize((224, 224))

                image_array = np.array(
                    resized_image,
                    dtype=np.float32
                )

                image_array = preprocess_input(image_array)

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                predicted_index = int(
                    np.argmax(predictions[0])
                )

                predicted_class = CLASS_NAMES[predicted_index]

                confidence = float(
                    predictions[0][predicted_index]
                ) * 100

                top_indices = np.argsort(
                    predictions[0]
                )[::-1][:3]

            info = DISEASE_INFO[predicted_class]

            st.markdown("---")
            st.markdown("## 📋 Hasil Deteksi")

            st.markdown(
                f"""
                <div class="result-card">
                    <h2>{info['name']}</h2>
                    <p>Hasil klasifikasi model VGG16</p>
                    <h1>{confidence:.2f}%</h1>
                    <p>Tingkat keyakinan prediksi model</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(confidence / 100, 1.0)
            )

            st.markdown("### Penjelasan Penyakit")
            st.write(info["description"])

            st.markdown("### 💡 Rekomendasi Penanganan")
            st.info(info["solution"])

            st.markdown("### 📊 Top 3 Prediksi Model")

            for index in top_indices:

                class_name = CLASS_NAMES[index]

                score = float(
                    predictions[0][index]
                ) * 100

                st.write(
                    f"**{DISEASE_INFO[class_name]['name']}** "
                    f"— {score:.2f}%"
                )

                st.progress(
                    min(score / 100, 1.0)
                )

            st.warning(
                "Hasil merupakan prediksi model AI, bukan "
                "diagnosis pertanian yang pasti. Lakukan "
                "pemeriksaan lanjutan untuk memastikan "
                "kondisi tanaman."
            )

    else:
        st.info(
            "Silakan unggah gambar daun tomat terlebih dahulu."
        )

# ==================================================
# 8. HALAMAN INFORMASI PENYAKIT
# ==================================================

elif menu == "Informasi Penyakit":

    st.markdown(
        '<div class="section-title">🌱 Informasi Penyakit Daun Tomat</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Berikut merupakan 10 kategori klasifikasi "
        "yang digunakan oleh model Tomato Care."
    )

    for key, info in DISEASE_INFO.items():

        with st.expander(info["name"]):

            st.write("**Deskripsi:**")
            st.write(info["description"])

            st.write("**Rekomendasi Penanganan:**")
            st.write(info["solution"])

# ==================================================
# 9. HALAMAN TENTANG APLIKASI
# ==================================================

elif menu == "Tentang Aplikasi":

    st.markdown("""
    <div class="hero">
        <h1>ABOUT TOMATO CARE</h1>
        <p>Smart Agriculture Based on Artificial Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Tentang Proyek")

    st.write(
        "Tomato Care merupakan aplikasi berbasis web yang "
        "dikembangkan untuk membantu mengidentifikasi penyakit "
        "daun tomat menggunakan teknologi Pengolahan Citra Digital."
    )

    st.markdown("### Teknologi yang Digunakan")

    technologies = [
        "Python",
        "Streamlit",
        "TensorFlow dan Keras",
        "VGG16",
        "NumPy",
        "Pillow"
    ]

    for tech in technologies:
        st.write(f"• {tech}")

    st.markdown("### Model Klasifikasi")

    st.write(
        "Model menggunakan arsitektur VGG16 untuk "
        "mengklasifikasikan gambar ke dalam 10 kategori daun tomat."
    )

    st.markdown("### Tujuan Aplikasi")

    st.write(
        "Membantu pengguna memperoleh informasi awal mengenai "
        "kondisi daun tomat melalui sistem klasifikasi berbasis AI."
    )

# ==================================================
# ==================================================
# ==================================================

# ==================================================


# ==================================================
# 10. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <style>
    .footer {
        text-align: center;
        color: #819084;
        padding: 25px 10px;
        font-size: 13px;
        line-height: 1.8;
    }

    .footer h3 {
        color: #247447;
        font-size: 20px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .footer .creator {
        color: #247447;
        font-weight: 600;
        font-size: 14px;
    }
    </style>

    <div class="footer">
        <h3>🍅 TOMATO CARE</h3>
        <p>Smart Tomato Disease Detection System</p>
        <p>Final Project - Pengolahan Citra Digital</p>
        <p class="creator">
            Developed by Fadel Ahmad Prasetya
        </p>
        <p>© 2026 Tomato Care. All Rights Reserved.</p>
    </div>
    """,
    unsafe_allow_html=True
)
