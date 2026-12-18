"""Konfigurasi path data, topik layanan, dan pemuat API key Gemini."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"

ARTICLES_CSV_PATH = PROCESSED_DIR / "articles_dataset.csv"
CHUNKS_JSON_PATH = PROCESSED_DIR / "wargacare_chunks.json"
STATS_JSON_PATH = PROCESSED_DIR / "corpus_stats.json"
FALLBACK_KB_PATH = KNOWLEDGE_BASE_DIR / "panduan_dasar_adminduk.json"

REQUEST_TIMEOUT = 12
SCRAPE_DELAY = 0.4
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

TOPIC_CATEGORIES = [
    "KTP Baru (e-KTP)",
    "Kartu Keluarga (KK)",
    "Akta Kelahiran",
    "Pindah Domisili",
    "KTP Hilang / Rusak",
    "IKD & Layanan Digital",
]

PREFERRED_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
]


def get_gemini_api_key() -> str | None:
    """Ambil API key Gemini dari .env lokal atau st.secrets (Streamlit Cloud)."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    candidate_keys = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_KEY")

    for key_name in candidate_keys:
        val = os.getenv(key_name)
        if val and val.strip():
            clean_val = val.strip()
            os.environ.setdefault("GOOGLE_API_KEY", clean_val)
            os.environ.setdefault("GEMINI_API_KEY", clean_val)
            return clean_val

    try:
        import streamlit as st

        for key_name in candidate_keys:
            if key_name in st.secrets:
                val = str(st.secrets[key_name]).strip()
                if val:
                    os.environ.setdefault("GOOGLE_API_KEY", val)
                    os.environ.setdefault("GEMINI_API_KEY", val)
                    return val
    except Exception:
        pass

    return None
