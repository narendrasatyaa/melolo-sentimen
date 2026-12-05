
import json
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen Melolo",
    page_icon="",
    layout="centered"
)

# Konfigurasi model
MODEL_DIR = "indobert-melolo"

with open(f"{MODEL_DIR}/prediction_config.json", "r") as file:
    config = json.load(file)

MAX_LENGTH = config["max_length"]
THRESHOLD = config["threshold"]

# Pilih device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


tokenizer, model = load_model()


def predict_sentiment(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    positive_probability = probabilities[1].item()

    if positive_probability >= THRESHOLD:
        sentiment = "Positif"
        confidence = positive_probability
    else:
        sentiment = "Negatif"
        confidence = 1 - positive_probability

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "negative_probability": probabilities[0].item(),
        "positive_probability": positive_probability
    }


# Tampilan aplikasi
st.title("Analisis Sentimen Ulasan Melolo")
st.write(
    "Masukkan ulasan pengguna aplikasi Melolo "
    "untuk mengetahui sentimennya."
)

review = st.text_area(
    "Teks Ulasan",
    placeholder="Contoh: Aplikasi ini sangat bagus dan ceritanya menarik...",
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

        if result["sentiment"] == "Positif":
            st.success("Sentimen: Positif")
        else:
            st.error("Sentimen: Negatif")

        st.metric(
            "Confidence Score",
            f'{result["confidence"] * 100:.2f}%'
        )

        st.write("**Probabilitas masing-masing kelas:**")
        st.write(
            f'Negatif: {result["negative_probability"] * 100:.2f}%'
        )
        st.progress(result["negative_probability"])

        st.write(
            f'Positif: {result["positive_probability"] * 100:.2f}%'
        )
        st.progress(result["positive_probability"])
