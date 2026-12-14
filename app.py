import streamlit as st
import torch
import re
# import emoji
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Konfigurasi Halaman
st.set_page_config(
    page_title="Analisis Sentimen Melolo",
    page_icon="🎬",
    layout="centered"
)

# Konfigurasi Model
MODEL_DIR = "indobert-melolo" 
MAX_LENGTH = 128

# Pilih Device (GPU jika ada, CPU jika tidak)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# --- PREPROCESSING (Sama dengan yang di Colab) ---
kamus_alay = {
    'gk':'tidak','gak':'tidak','ga':'tidak','g':'tidak','nggak':'tidak','enggak':'tidak',
    'bgt':'banget','bngt':'banget','bnyk':'banyak','byk':'banyak','bnyak':'banyak',
    'apk':'aplikasi','jd':'jadi','sdh':'sudah','udh':'sudah','dah':'sudah',
    'blm':'belum','judol':'judi online','pinjol':'pinjaman online',
    'iklannya':'iklan','iklanya':'iklan','gajelas':'tidak jelas','gx':'tidak','tdk':'tidak',
    'aja':'saja','aj':'saja','sm':'sama','sma':'sama','kyk':'seperti','kek':'seperti',
    'bikin':'membuat','buat':'untuk','biar':'supaya','skrng':'sekarang','skrg':'sekarang',
    'krn':'karena','karna':'karena','tp':'tapi','tpi':'tapi','dg':'dengan','dgn':'dengan',
    'yg':'yang','utk':'untuk','bs':'bisa','jg':'juga','klo':'kalau','kalo':'kalau',
    'rb':'ribu','hr':'hari','bln':'bulan','thn':'tahun'
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'@\w+|#\w+', ' ', text)
    
    # Trik hapus emoji & karakter non-ASCII tanpa library 'emoji'
    text = text.encode('ascii', 'ignore').decode('ascii') 
    
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [kamus_alay.get(w, w) for w in text.split()]
    return ' '.join(tokens)


# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    model_name = "narendrasatyaa/sentimen-melolo"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# --- FUNGSI PREDIKSI 3 KELAS ---
def predict_sentiment(text):
    # 1. Preprocessing
    cleaned_text = clean_text(text)

    # 2. Tokenisasi
    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    # 3. Inferensi
    with torch.no_grad():
        outputs = model(**inputs)
        # Hitung probabilitas dengan Softmax untuk 3 kelas
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    # 4. Ambil probabilitas tiap kelas
    neg_prob = probabilities[0].item()
    net_prob = probabilities[1].item()
    pos_prob = probabilities[2].item()

    # 5. Tentukan kelas dengan probabilitas tertinggi
    max_prob = max(neg_prob, net_prob, pos_prob)
    
    if max_prob == neg_prob:
        sentiment = "Negatif"
    elif max_prob == net_prob:
        sentiment = "Netral"
    else:
        sentiment = "Positif"

    return {
        "sentiment": sentiment,
        "confidence": max_prob,
        "neg_prob": neg_prob,
        "net_prob": net_prob,
        "pos_prob": pos_prob,
        "cleaned_text": cleaned_text
    }

# --- TAMPILAN APLIKASI ---
st.title("🎬 Analisis Sentimen Ulasan Melolo")
st.write("Masukkan ulasan pengguna aplikasi Melolo untuk mengetahui sentimennya (Negatif, Netral, atau Positif).")

review = st.text_area(
    "Teks Ulasan",
    placeholder="Contoh: Banyak iklan judol bikin males nonton...",
    height=150
)

if st.button("Analisis Sentimen", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        with st.spinner("Sedang menganalisis sentimen..."):
            result = predict_sentiment(review)

        st.divider()
        st.subheader("Hasil Analisis")

        # Tampilan Hasil Utama
        if result["sentiment"] == "Positif":
            st.success(f"Sentimen: **{result['sentiment']}**")
        elif result["sentiment"] == "Netral":
            st.info(f"Sentimen: **{result['sentiment']}**")
        else:
            st.error(f"Sentimen: **{result['sentiment']}**")

        st.metric("Tingkat Keyakinan (Confidence)", f"{result['confidence'] * 100:.2f}%")

        # Detail Probabilitas
        st.write("**Probabilitas masing-masing kelas:**")
        
        st.write(f"Negatif: {result['neg_prob'] * 100:.2f}%")
        st.progress(result['neg_prob'])

        st.write(f"Netral: {result['net_prob'] * 100:.2f}%")
        st.progress(result['net_prob'])

        st.write(f"Positif: {result['pos_prob'] * 100:.2f}%")
        st.progress(result['pos_prob'])

        with st.expander("Lihat teks setelah preprocessing"):
            st.code(result["cleaned_text"], language="text")