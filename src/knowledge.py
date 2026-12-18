"""Mesin retrieval NLP berbasis TF-IDF + Cosine Similarity untuk korpus WargaCare."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import CHUNKS_JSON_PATH, FALLBACK_KB_PATH

INDONESIAN_STOPWORDS: list[str] = [
    "ada", "adalah", "adanya", "adapun", "agak", "agar", "akan", "akankah",
    "akhir", "akhirnya", "aku", "amat", "anda", "antar", "antara", "apa",
    "apabila", "apakah", "apalagi", "atau", "atas", "awal", "bagai",
    "bagaimana", "bagi", "bagian", "bahkan", "bahwa", "baik", "bakal",
    "banyak", "baru", "bawah", "beberapa", "begini", "begitu", "belum",
    "benar", "berada", "berapa", "berbagai", "berikut", "berdasarkan",
    "bersama", "besar", "bila", "bisa", "boleh", "buat", "bukan", "bulan",
    "cara", "cukup", "dalam", "dan", "dapat", "dari", "daripada", "datang",
    "dekat", "demi", "demikian", "dengan", "depan", "di", "dia", "diantara",
    "diberi", "diberikan", "dibuat", "didapat", "digunakan", "dilakukan",
    "dimana", "diminta", "dinyatakan", "dipakai", "diperoleh", "dirinya",
    "disampaikan", "disebut", "disini", "ditetapkan", "ditemukan", "dua",
    "dulu", "empat", "enak", "enggak", "entah", "guna", "gunakan", "hal",
    "hampir", "hanya", "hari", "harus", "hendak", "hingga", "ia", "ialah",
    "ibu", "ikut", "ingat", "ingin", "ini", "itu", "jadi", "jangan", "jauh",
    "jika", "juga", "jumlah", "justru", "kala", "kalau", "kali", "kami",
    "kamu", "kapan", "karena", "kata", "ke", "kecil", "kedua", "keluar",
    "kembali", "kemudian", "kenapa", "kepada", "ketika", "khusus", "kini",
    "kira", "kita", "kok", "kurang", "lagi", "lain", "lainnya", "lalu",
    "lama", "langsung", "lanjut", "lebih", "lewat", "lima", "luar", "macam",
    "maka", "makin", "malah", "mampu", "mana", "manakala", "masa", "masih",
    "masing", "masuk", "mau", "maupun", "melainkan", "melakukan", "melalui",
    "memang", "membantu", "memberi", "memberikan", "membuat", "memiliki",
    "meminta", "memperoleh", "menjadi", "menjelaskan", "menurut", "mereka",
    "merupakan", "meski", "meskipun", "milik", "misal", "misalnya", "mulai",
    "mungkin", "nah", "naik", "namun", "nanti", "nya", "oleh", "orang",
    "pada", "padahal", "paling", "panjang", "para", "pasti", "per", "perlu",
    "pernah", "pertama", "pula", "pun", "punya", "rasa", "rata", "rupanya",
    "saat", "saja", "saling", "sama", "sambil", "sampai", "sana", "sangat",
    "satu", "saya", "sebab", "sebagai", "sebagaimana", "sebagian", "sebaiknya",
    "sebelum", "sebenarnya", "secara", "sedang", "sedangkan", "sedikit",
    "segera", "sehingga", "sejak", "sejauh", "sekali", "sekarang", "sekitar",
    "selain", "selalu", "selama", "seluruh", "semakin", "sementara", "semua",
    "semula", "sendiri", "seolah", "seorang", "seperti", "sering", "serta",
    "sesuai", "sesuatu", "setelah", "setiap", "siap", "siapa", "sini", "situ",
    "soal", "suatu", "sudah", "supaya", "tadi", "tahu", "tahun", "tak",
    "tambah", "tampak", "tanpa", "tapi", "telah", "teman", "tempat", "tengah",
    "tentang", "tentu", "terdapat", "terhadap", "terjadi", "terlebih",
    "termasuk", "ternyata", "tersebut", "tertentu", "terus", "terutama",
    "tetap", "tetapi", "tiap", "tidak", "tiga", "tinggi", "toh", "turut",
    "ujar", "umum", "untuk", "usai", "waduh", "wah", "waktu", "walau",
    "walaupun", "warga", "ya", "yaitu", "yakni", "yang",
]

QUERY_EXPANSIONS: dict[str, str] = {
    "ktp": "kartu tanda penduduk e-ktp ktp-el perekaman",
    "ektp": "e-ktp ktp elektronik kartu tanda penduduk",
    "e-ktp": "ktp elektronik kartu tanda penduduk",
    "kk": "kartu keluarga anggota keluarga pecah kk",
    "akta": "akta kelahiran akte lahir catatan sipil",
    "lahir": "kelahiran akta kelahiran surat keterangan lahir",
    "domisili": "pindah domisili alamat surat pindah skpwni",
    "pindah": "pindah domisili skpwni antar kota kabupaten provinsi",
    "skpwni": "surat keterangan pindah warga negara indonesia domisili",
    "hilang": "ktp hilang surat kehilangan polisi polsek cetak ulang",
    "rusak": "ktp rusak patah terkelupas cetak ulang ganti ktp",
    "ikd": "identitas kependudukan digital ktp digital qr code",
    "dukcapil": "dinas kependudukan dan pencatatan sipil kemendagri",
    "rt": "rukun tetangga pengantar rt rw",
    "rw": "rukun warga pengantar rt rw",
    "nik": "nomor induk kependudukan",
}


def expand_query(query: str) -> str:
    """Perluas query user dengan sinonim dan kepanjangan singkatan Adminduk."""
    tokens = re.findall(r"[a-zA-Z0-9\-]+", query.lower())
    expansions: list[str] = [query]
    for tok in tokens:
        if tok in QUERY_EXPANSIONS:
            expansions.append(QUERY_EXPANSIONS[tok])
    return " ".join(expansions)


class WargaCareKnowledgeBase:
    """Indeks TF-IDF atas potongan artikel hasil scraping dan basis panduan."""

    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        records: list[dict[str, Any]] = []

        if CHUNKS_JSON_PATH.exists():
            try:
                with CHUNKS_JSON_PATH.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    records.extend(data)
            except Exception:
                pass

        # Tambahkan ringkasan panduan dasar sebagai jangkar akurasi jika korpus kecil/kosong
        if FALLBACK_KB_PATH.exists():
            try:
                with FALLBACK_KB_PATH.open("r", encoding="utf-8") as f:
                    kb_items = json.load(f)
                for idx, item in enumerate(kb_items, start=1):
                    text_parts = [
                        item.get("title", ""),
                        "Syarat: " + "; ".join(item.get("syarat", [])),
                        "Alur: " + " ".join(item.get("alur", [])),
                        f"Estimasi: {item.get('estimasi_waktu', '')}. Biaya: {item.get('biaya', '')}",
                    ]
                    records.append(
                        {
                            "chunk_id": f"KB-{idx:02d}",
                            "article_id": f"KB-{idx:02d}",
                            "topic_category": item.get("topic_category", "Umum"),
                            "title": item.get("title", "Panduan Adminduk"),
                            "source_domain": item.get("source_domain", "dukcapil.kemendagri.go.id"),
                            "published_date": "2026-01-01",
                            "url": item.get("url", "https://dukcapil.kemendagri.go.id/"),
                            "text": " ".join(text_parts),
                        }
                    )
            except Exception:
                pass

        self.chunks = records
        if not self.chunks:
            return

        corpus = [
            f"{c.get('topic_category', '')} {c.get('title', '')} {c.get('text', '')}"
            for c in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=INDONESIAN_STOPWORDS,
            max_features=12000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        topic_filter: str | None = None,
        diverse_articles: bool = True,
    ) -> list[dict[str, Any]]:
        """Cari Top-K potongan artikel paling relevan berdasarkan TF-IDF cosine similarity."""
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        expanded = expand_query(query)
        q_vec = self.vectorizer.transform([expanded])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        ranked_indices = np.argsort(scores)[::-1]
        results: list[dict[str, Any]] = []
        seen_articles: set[str] = set()

        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.01 and len(results) >= 2:
                break

            chunk = self.chunks[int(idx)]
            if topic_filter and chunk.get("topic_category") != topic_filter:
                continue

            art_key = chunk.get("url") or chunk.get("article_id") or chunk.get("chunk_id")
            if diverse_articles and art_key in seen_articles:
                continue
            seen_articles.add(str(art_key))

            results.append(
                {
                    "chunk_id": chunk.get("chunk_id", ""),
                    "article_id": chunk.get("article_id", ""),
                    "topic_category": chunk.get("topic_category", ""),
                    "title": chunk.get("title", ""),
                    "source_domain": chunk.get("source_domain", ""),
                    "published_date": chunk.get("published_date", ""),
                    "url": chunk.get("url", ""),
                    "text": chunk.get("text", ""),
                    "score": round(score, 4),
                }
            )
            if len(results) >= top_k:
                break

        return results
