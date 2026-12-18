# WargaCare — Chatbot Informasi Administrasi Kependudukan Indonesia

Aplikasi web berbasis **Python + Streamlit** untuk membantu masyarakat Indonesia menanyakan persyaratan, alur pengurusan, biaya resmi, dan solusi kendala layanan Administrasi Kependudukan (Adminduk):

1. **Cara Membuat KTP Elektronik (e-KTP) Pemula / Baru**
2. **Persyaratan Membuat & Memperbarui Kartu Keluarga (KK)**
3. **Cara Mengurus Akta Kelahiran**
4. **Prosedur Pindah Domisili (Dalam & Antar Daerah / SKPWNI)**
5. **Cara Mengurus KTP Hilang atau Rusak**
6. **Aktivasi Identitas Kependudukan Digital (IKD)**

## Arsitektur Sains Data & AI

- **Web Scraping (`scripts/scrape_sources.py`)**: Mengumpulkan artikel berita & portal layanan publik Indonesia menggunakan `requests` dan `beautifulsoup4`, membersihkan HTML, mengklasifikasi topik, dan membentuk dataset CSV serta chunk teks RAG.
- **Mesin Retrieval NLP (`src/knowledge.py`)**: `TfidfVectorizer` (unigram + bigram, `sublinear_tf=True`, stopwords Bahasa Indonesia, serta Query Expansion singkatan Adminduk) + `cosine_similarity`.
- **LLM + Tool Calling (`src/llm_service.py`, `src/tools.py`)**: LangChain + `ChatGoogleGenerativeAI` dengan auto-fallback model Gemini dan `@tool` terstruktur `cek_panduan_dokumen_adminduk`.
- **Exploratory Data Analysis (`src/analytics.py`)**: Analisis distribusi topik, media sumber, statistik panjang artikel, serta ekstraksi Top-15 kata kunci TF-IDF menggunakan `pandas` dan `numpy`.

## Menjalankan Secara Lokal

1. Aktifkan virtual environment dan install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Pastikan file `.env` berisi API key Gemini (`GOOGLE_API_KEY`, `GEMINI_API_KEY`, atau `GEMINI_KEY`).
3. Jalankan scraper untuk mengumpulkan korpus berita terbaru:
   ```bash
   python scripts/scrape_sources.py
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

## Deploy ke Streamlit Community Cloud

1. Push repositori ini ke GitHub (file `.env` sudah di-ignore oleh `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan pilih repositori Anda dengan main file `app.py`.
3. Pada menu **Settings → Secrets**, tambahkan:
   ```toml
   GEMINI_API_KEY = "MASUKKAN_API_KEY_GEMINI_ANDA"
   ```
4. Klik **Deploy**.
