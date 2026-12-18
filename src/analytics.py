"""Modul Exploratory Data Analysis (EDA) korpus berita Adminduk."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ARTICLES_CSV_PATH, CHUNKS_JSON_PATH, STATS_JSON_PATH
from src.knowledge import INDONESIAN_STOPWORDS, expand_query


def load_articles_df() -> pd.DataFrame:
    """Muat dataset artikel hasil scraping ke Pandas DataFrame."""
    if not ARTICLES_CSV_PATH.exists():
        return pd.DataFrame(
            columns=[
                "article_id",
                "topic_category",
                "title",
                "source_domain",
                "published_date",
                "url",
                "word_count",
                "clean_text",
            ]
        )
    df = pd.read_csv(ARTICLES_CSV_PATH)
    if "word_count" in df.columns:
        df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)
    return df


def get_corpus_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Hitung metrik ringkasan korpus hasil scraping."""
    total_chunks = 0
    scraped_at = "-"

    if STATS_JSON_PATH.exists():
        try:
            with STATS_JSON_PATH.open("r", encoding="utf-8") as f:
                stats = json.load(f)
            total_chunks = int(stats.get("total_chunks", 0))
            scraped_at = str(stats.get("scraped_at", "-"))[:19].replace("T", " ")
        except Exception:
            pass
    elif CHUNKS_JSON_PATH.exists():
        try:
            with CHUNKS_JSON_PATH.open("r", encoding="utf-8") as f:
                total_chunks = len(json.load(f))
        except Exception:
            pass

    if df.empty:
        return {
            "total_articles": 0,
            "total_chunks": total_chunks,
            "unique_domains": 0,
            "avg_word_count": 0,
            "median_word_count": 0,
            "scraped_at": scraped_at,
        }

    word_counts = df["word_count"].to_numpy(dtype=float)
    return {
        "total_articles": int(len(df)),
        "total_chunks": total_chunks,
        "unique_domains": int(df["source_domain"].nunique()),
        "avg_word_count": int(np.round(np.mean(word_counts))),
        "median_word_count": int(np.round(np.median(word_counts))),
        "scraped_at": scraped_at,
    }


def get_topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Distribusi jumlah artikel per kategori topik."""
    if df.empty:
        return pd.DataFrame(columns=["Topik", "Jumlah Artikel"])
    counts = (
        df["topic_category"]
        .value_counts()
        .reset_index()
        .rename(columns={"topic_category": "Topik", "count": "Jumlah Artikel"})
    )
    return counts


def get_domain_distribution(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Distribusi media/domain sumber artikel terbanyak."""
    if df.empty:
        return pd.DataFrame(columns=["Media Sumber", "Jumlah Artikel"])
    counts = (
        df["source_domain"]
        .value_counts()
        .head(top_n)
        .reset_index()
        .rename(columns={"source_domain": "Media Sumber", "count": "Jumlah Artikel"})
    )
    return counts


def extract_top_tfidf_keywords(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Ekstrak Top-N kata kunci TF-IDF terpopuler di korpus Adminduk."""
    if df.empty:
        return pd.DataFrame(columns=["Kata Kunci", "Skor TF-IDF"])

    texts = (df["title"].fillna("") + " " + df["clean_text"].fillna("")).tolist()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=INDONESIAN_STOPWORDS,
        sublinear_tf=True,
        max_features=3000,
    )
    mat = vec.fit_transform(texts)
    mean_scores = np.asarray(mat.mean(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())

    top_idx = np.argsort(mean_scores)[::-1][:top_n]
    return pd.DataFrame(
        {
            "Kata Kunci": terms[top_idx],
            "Skor TF-IDF": np.round(mean_scores[top_idx], 4),
        }
    )


def search_articles_by_keyword(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Cari dan urutkan artikel dalam DataFrame menggunakan TF-IDF cosine similarity."""
    if df.empty or not query.strip():
        return df

    texts = (
        df["topic_category"].fillna("")
        + " "
        + df["title"].fillna("")
        + " "
        + df["clean_text"].fillna("")
    ).tolist()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=INDONESIAN_STOPWORDS,
        sublinear_tf=True,
    )
    mat = vec.fit_transform(texts)
    q_vec = vec.transform([expand_query(query)])
    scores = cosine_similarity(q_vec, mat).flatten()

    out = df.copy()
    out["relevansi_tfidf"] = np.round(scores, 4)
    out = out[out["relevansi_tfidf"] > 0.01].sort_values("relevansi_tfidf", ascending=False)
    return out
