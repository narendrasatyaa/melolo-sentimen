# Analisis Sentimen Ulasan Aplikasi Melolo Menggunakan IndoBERT

## Deskripsi

Proyek ini merupakan implementasi analisis sentimen terhadap ulasan pengguna aplikasi **Melolo** menggunakan pendekatan Deep Learning berbasis Transformer, yaitu **IndoBERT**.

Sistem mengklasifikasikan ulasan pengguna ke dalam dua kategori sentimen:
- **Positif**: Ulasan dengan rating bintang 5.
- **Negatif**: Ulasan dengan rating bintang 1.

Model dilatih menggunakan dataset ulasan aplikasi Melolo yang telah melalui tahap preprocessing, pembagian dataset, dan penyeimbangan kelas menggunakan teknik undersampling pada data training.

## Teknologi

- Python
- PyTorch
- Hugging Face Transformers
- IndoBERT (`indobenchmark/indobert-base-p1`)
- Streamlit

## Dataset

Dataset berasal dari ulasan pengguna aplikasi Melolo dengan ketentuan:
- Rating 1 dikategorikan sebagai sentimen negatif.
- Rating 5 dikategorikan sebagai sentimen positif.
- Data duplikat dan ulasan dengan konflik label dihapus.
- Data training diseimbangkan menggunakan teknik undersampling.
- Data validation dan testing tetap mempertahankan distribusi kelas aslinya.

## Model

Model yang digunakan adalah IndoBERT dengan arsitektur `AutoModelForSequenceClassification` untuk klasifikasi dua kelas.

Konfigurasi pelatihan:
- Maximum sequence length: 128 token
- Jumlah kelas: 2
- Epoch: 5
- Batch size: 16
- Learning rate: 2e-5
- Optimizer: AdamW
- Decision threshold sentimen positif: 0.90

## Hasil Evaluasi

Evaluasi dilakukan menggunakan data testing dengan threshold yang telah ditentukan melalui proses tuning pada data validation.

| Metrik | Nilai |
|---|---:|
| Accuracy | 94.66% |
| Macro Precision | 58.50% |
| Macro Recall | 84.40% |
| Macro F1-Score | 62.69% |
| F1-Score Negatif | 97.23% |
| F1-Score Positif | 28.15% |

**Catatan:** Dataset testing memiliki distribusi kelas yang tidak seimbang. Oleh karena itu, evaluasi tidak hanya mengandalkan accuracy, tetapi juga memperhatikan macro F1-score dan performa masing-masing kelas.

## Struktur Proyek

```text
melolo-sentimen/
├── indobert-melolo/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   ├── vocab.txt
│   └── prediction_config.json
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Menjalankan Aplikasi

Aplikasi web dikembangkan menggunakan Streamlit.

```bash
# Clone repository
git clone https://github.com/narendrasatyaa/melolo-sentimen.git

# Masuk ke direktori proyek
cd melolo-sentimen

# Buat virtual environment
python3 -m venv venv

# Aktifkan virtual environment (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Jalankan aplikasi
streamlit run app.py
```

## Fitur Aplikasi

- Input teks ulasan pengguna.
- Prediksi sentimen positif atau negatif.
- Menampilkan confidence score hasil prediksi.
- Menggunakan model IndoBERT yang telah dilatih dan disimpan secara lokal.

## Pengembang

Proyek ini dikembangkan sebagai implementasi pembelajaran dan penerapan Deep Learning untuk analisis sentimen ulasan aplikasi.