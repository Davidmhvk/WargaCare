"""Web scraper berita & portal layanan publik Indonesia untuk korpus WargaCare.

Mengumpulkan artikel terkait layanan Administrasi Kependudukan (Adminduk):
1. KTP Baru (e-KTP)
2. Kartu Keluarga (KK)
3. Akta Kelahiran
4. Pindah Domisili (SKPWNI)
5. KTP Hilang / Rusak
6. IKD & Layanan Digital

Menghasilkan:
- data/processed/articles_dataset.csv
- data/processed/wargacare_chunks.json
- data/processed/corpus_stats.json
"""

from __future__ import annotations

import base64
import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlparse

import requests
from bs4 import BeautifulSoup

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    ARTICLES_CSV_PATH,
    CHUNKS_JSON_PATH,
    PROCESSED_DIR,
    REQUEST_TIMEOUT,
    SCRAPE_DELAY,
    STATS_JSON_PATH,
    USER_AGENT,
)

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

TRUSTED_DOMAINS = (
    "indonesia.go.id",
    "kemendagri.go.id",
    "menpan.go.id",
    "kompas.com",
    "detik.com",
    "cnbcindonesia.com",
    "tempo.co",
    "antaranews.com",
    "tribunnews.com",
    "liputan6.com",
    "kumparan.com",
    "katadata.co.id",
    "cnnindonesia.com",
    "sindonews.com",
    "okezone.com",
    "suara.com",
    "bisnis.com",
    "kontan.co.id",
    "republika.co.id",
    "mediaindonesia.com",
    "tirto.id",
    "idntimes.com",
    "grid.id",
    "go.id",
)

SEARCH_QUERIES: list[tuple[str, str]] = [
    ("KTP Baru (e-KTP)", "syarat buat ktp baru dukcapil terbaru"),
    ("KTP Baru (e-KTP)", "cara membuat e-ktp pemula dukcapil"),
    ("Kartu Keluarga (KK)", "syarat membuat kartu keluarga baru dukcapil"),
    ("Kartu Keluarga (KK)", "cara mengurus kartu keluarga online dukcapil"),
    ("Akta Kelahiran", "syarat mengurus akta kelahiran terbaru dukcapil"),
    ("Akta Kelahiran", "cara membuat akta kelahiran anak gratis"),
    ("Pindah Domisili", "prosedur pindah domisili ktp kk skpwni"),
    ("Pindah Domisili", "cara mengurus surat pindah domisili dukcapil"),
    ("KTP Hilang / Rusak", "cara mengurus ktp hilang atau rusak dukcapil"),
    ("KTP Hilang / Rusak", "syarat cetak ulang ktp rusak hilang"),
    ("IKD & Layanan Digital", "cara aktivasi identitas kependudukan digital ikd"),
    ("IKD & Layanan Digital", "cara daftar ikd dukcapil ktp digital"),
]

TOPIC_KEYWORDS: dict[str, list[str]] = {
    "KTP Hilang / Rusak": [
        "ktp hilang",
        "ktp rusak",
        "kehilangan ktp",
        "cetak ulang ktp",
        "ganti ktp",
        "surat kehilangan",
        "polsek",
        "rusak",
        "hilang",
    ],
    "Pindah Domisili": [
        "pindah domisili",
        "surat pindah",
        "skpwni",
        "antar kabupaten",
        "antar kota",
        "antar provinsi",
        "pindah alamat",
        "domisili",
    ],
    "Akta Kelahiran": [
        "akta kelahiran",
        "akte kelahiran",
        "kelahiran anak",
        "surat keterangan lahir",
        "f-2.01",
        "akta lahir",
    ],
    "Kartu Keluarga (KK)": [
        "kartu keluarga",
        "pecah kk",
        "pisah kk",
        "tambah anggota keluarga",
        "f-1.02",
        "buat kk",
        "bikin kk",
    ],
    "IKD & Layanan Digital": [
        "identitas kependudukan digital",
        "ikd",
        "ktp digital",
        "aktivasi ikd",
        "qr code ikd",
    ],
    "KTP Baru (e-KTP)": [
        "buat ktp",
        "bikin ktp",
        "membuat ktp",
        "e-ktp",
        "ktp-el",
        "ktp pemula",
        "perekaman ktp",
        "usia 17 tahun",
    ],
}

NOISE_PATTERNS = (
    "baca juga",
    "simak video",
    "advertisement",
    "scroll to continue",
    "copyright",
    "ikuti berita",
    "dapatkan informasi",
    "whatsapp channel",
    "halaman selanjutnya",
    "artikel ini telah tayang",
    "simak berita",
    "lihat juga",
    "saksikan live",
    "komentar",
)


def decode_google_news_url(url: str) -> str | None:
    """Coba ekstrak URL asli dari tautan Google News RSS jika memungkinkan."""
    if "news.google.com" not in url:
        return url
    try:
        parsed = urlparse(url)
        parts = parsed.path.split("/")
        for part in parts:
            if part.startswith("CBMi") or part.startswith("CAIi"):
                padded = part + "=" * (-len(part) % 4)
                raw = base64.urlsafe_b64decode(padded)
                match = re.search(rb"https?://[^\x00-\x1f\x7f\"'<>]+", raw)
                if match:
                    return match.group(0).decode("utf-8", errors="ignore")
    except Exception:
        pass
    return None


def extract_bing_target_url(url: str) -> str:
    """Ekstrak parameter url= dari tautan redirect Bing News jika ada."""
    if "bing.com/news/apiclick" in url:
        qs = parse_qs(urlparse(url).query)
        if "url" in qs and qs["url"]:
            return qs["url"][0]
    return url


def fetch_rss_candidates(session: requests.Session) -> list[dict[str, str]]:
    """Kumpulkan kandidat artikel dari Bing News RSS dan Google News RSS."""
    candidates: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for default_topic, query in SEARCH_QUERIES:
        encoded = quote_plus(query)
        feed_urls = [
            f"https://www.bing.com/news/search?q={encoded}&format=rss&mkt=id-ID",
            f"https://news.google.com/rss/search?q={encoded}&hl=id&gl=ID&ceid=ID:id",
        ]

        for feed_url in feed_urls:
            try:
                resp = session.get(feed_url, timeout=REQUEST_TIMEOUT)
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.content)
                items = root.findall(".//item")
                for item in items[:10]:
                    title = (item.findtext("title") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    pub_date = (item.findtext("pubDate") or "").strip()

                    if not link or not title:
                        continue

                    if "bing.com/news/apiclick" in link:
                        link = extract_bing_target_url(link)
                    elif "news.google.com" in link:
                        decoded = decode_google_news_url(link)
                        if not decoded:
                            continue
                        link = decoded

                    clean_url = link.split("#")[0].strip()
                    if clean_url in seen_urls:
                        continue
                    seen_urls.add(clean_url)

                    domain = urlparse(clean_url).netloc.lower().replace("www.", "")
                    candidates.append(
                        {
                            "url": clean_url,
                            "title": title,
                            "published_date": pub_date,
                            "source_domain": domain,
                            "hint_topic": default_topic,
                        }
                    )
            except Exception:
                continue
            time.sleep(0.25)

    # Prioritaskan domain tepercaya di urutan atas
    def domain_priority(item: dict[str, str]) -> int:
        dom = item["source_domain"]
        for idx, trusted in enumerate(TRUSTED_DOMAINS):
            if trusted in dom:
                return idx
        return len(TRUSTED_DOMAINS) + 1

    candidates.sort(key=domain_priority)
    return candidates


def classify_topic(title: str, text: str, fallback_topic: str) -> str:
    """Klasifikasikan kategori topik Adminduk berdasarkan bobot kata kunci."""
    combined = f"{title} {title} {text[:1500]}".lower()
    best_topic = fallback_topic
    best_score = 0

    for topic, keywords in TOPIC_KEYWORDS.items():
        score = sum(combined.count(kw) for kw in keywords)
        if score > best_score:
            best_score = score
            best_topic = topic

    return best_topic


def clean_article_html(html: str, fallback_title: str) -> tuple[str, str, str]:
    """Bersihkan HTML menjadi (judul, tanggal, teks_bersih)."""
    soup = BeautifulSoup(html, "html.parser")

    # Ambil judul terbaik
    title = fallback_title
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)
    elif soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(" ", strip=True)

    # Ambil tanggal terbit bila ada di meta tag
    pub_date = ""
    for meta_attr in (
        {"property": "article:published_time"},
        {"name": "publishdate"},
        {"name": "pubdate"},
        {"name": "date"},
    ):
        tag = soup.find("meta", attrs=meta_attr)
        if tag and tag.get("content"):
            pub_date = tag["content"].strip()[:10]
            break

    # Buang tag noise
    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
            "noscript",
            "iframe",
            "svg",
            "button",
        ]
    ):
        tag.decompose()

    # Cari container konten utama
    container = None
    selectors = [
        "article",
        "main",
        "div.read__content",
        "div.detail__body-text",
        "div.post-content",
        "div.entry-content",
        "div.article-content",
        "div.td-post-content",
        "div.content-detail",
    ]
    for sel in selectors:
        found = soup.select_one(sel)
        if found and len(found.get_text(" ", strip=True)) > 250:
            container = found
            break

    target = container or soup.body or soup
    paragraphs: list[str] = []
    seen_p: set[str] = set()

    for elem in target.find_all(["p", "li", "h2", "h3"]):
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if len(txt) < 30:
            continue
        low = txt.lower()
        if any(pat in low for pat in NOISE_PATTERNS):
            continue
        if txt in seen_p:
            continue
        seen_p.add(txt)
        paragraphs.append(txt)

    clean_text = "\n".join(paragraphs)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()
    return title, pub_date, clean_text


def is_relevant_adminduk(title: str, text: str) -> bool:
    """Pastikan artikel benar-benar membahas layanan Adminduk."""
    combined = f"{title} {text}".lower()
    core_terms = (
        "ktp",
        "e-ktp",
        "ktp-el",
        "kartu keluarga",
        "akta kelahiran",
        "akte kelahiran",
        "dukcapil",
        "domisili",
        "skpwni",
        "identitas kependudukan digital",
        "adminduk",
    )
    hits = sum(1 for term in core_terms if term in combined)
    return hits >= 2


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Pecah teks bersih menjadi chunk ~700-900 karakter dengan overlap."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            split_pos = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if split_pos > start:
                end = split_pos
        piece = text[start:end].strip()
        if len(piece) >= 120:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def normalize_date(raw_date: str) -> str:
    """Normalisasi tanggal RSS/HTML ke YYYY-MM-DD."""
    if not raw_date:
        return datetime.now().strftime("%Y-%m-%d")
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
        return raw_date[:10]
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def run_scraper(max_articles: int = 65) -> dict[str, Any]:
    """Jalankan pipeline scraping dan simpan CSV, JSON chunks, serta stats."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    print("[1/3] Mengambil daftar artikel dari RSS berita & portal...")
    candidates = fetch_rss_candidates(session)
    print(f"Ditemukan {len(candidates)} kandidat URL unik.")

    articles: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    print("[2/3] Mengunduh & membersihkan isi artikel...")
    for cand in candidates:
        if len(articles) >= max_articles:
            break

        url = cand["url"]
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            if resp.status_code != 200:
                continue
            content_type = resp.headers.get("Content-Type", "").lower()
            if "html" not in content_type and "xml" not in content_type:
                continue

            final_url = resp.url.split("#")[0]
            domain = urlparse(final_url).netloc.lower().replace("www.", "")
            title, meta_date, clean_text = clean_article_html(resp.text, cand["title"])

            norm_title = re.sub(r"\W+", "", title.lower())
            if not norm_title or norm_title in seen_titles:
                continue

            word_count = len(clean_text.split())
            if word_count < 110:
                continue

            if not is_relevant_adminduk(title, clean_text):
                continue

            seen_titles.add(norm_title)
            topic = classify_topic(title, clean_text, cand["hint_topic"])
            pub_date = normalize_date(meta_date or cand["published_date"])

            article_id = f"ART-{len(articles) + 1:03d}"
            articles.append(
                {
                    "article_id": article_id,
                    "topic_category": topic,
                    "title": title,
                    "source_domain": domain,
                    "published_date": pub_date,
                    "url": final_url,
                    "word_count": word_count,
                    "clean_text": clean_text,
                }
            )
            print(f"  + [{article_id}] ({topic}) {domain} - {title[:65]}")
        except Exception:
            continue
        finally:
            time.sleep(SCRAPE_DELAY)

    print(f"[3/3] Menyimpan {len(articles)} artikel & membentuk chunk RAG...")

    # Simpan CSV
    fieldnames = [
        "article_id",
        "topic_category",
        "title",
        "source_domain",
        "published_date",
        "url",
        "word_count",
        "clean_text",
    ]
    with ARTICLES_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(articles)

    # Bentuk & simpan chunks JSON
    chunks: list[dict[str, Any]] = []
    for art in articles:
        pieces = chunk_text(art["clean_text"], chunk_size=800, overlap=120)
        for idx, piece in enumerate(pieces, start=1):
            chunks.append(
                {
                    "chunk_id": f"{art['article_id']}-C{idx:02d}",
                    "article_id": art["article_id"],
                    "topic_category": art["topic_category"],
                    "title": art["title"],
                    "source_domain": art["source_domain"],
                    "published_date": art["published_date"],
                    "url": art["url"],
                    "text": piece,
                }
            )

    with CHUNKS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    topic_counts = dict(Counter(a["topic_category"] for a in articles))
    domain_counts = dict(Counter(a["source_domain"] for a in articles).most_common())
    stats = {
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "total_articles": len(articles),
        "total_chunks": len(chunks),
        "unique_domains": len(domain_counts),
        "topic_distribution": topic_counts,
        "domain_distribution": domain_counts,
    }
    with STATS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("Selesai! Ringkasan:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    run_scraper()
