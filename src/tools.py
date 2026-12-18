"""Tool terstruktur LangChain untuk checklist syarat & alur layanan Adminduk."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.config import FALLBACK_KB_PATH


def load_panduan_dasar() -> list[dict[str, Any]]:
    """Muat daftar panduan dasar 5+ layanan Adminduk dari JSON."""
    if not FALLBACK_KB_PATH.exists():
        return []
    with FALLBACK_KB_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _match_service_key(jenis_layanan: str) -> str:
    q = jenis_layanan.lower().strip()
    if any(k in q for k in ("hilang", "rusak", "patah", "ganti ktp", "cetak ulang")):
        return "ktp_hilang_rusak"
    if any(k in q for k in ("pindah", "domisili", "skpwni", "mutasi")):
        return "pindah_domisili"
    if any(k in q for k in ("akta", "akte", "lahir", "kelahiran", "bayi")):
        return "akta_kelahiran"
    if any(k in q for k in ("kk", "kartu keluarga", "keluarga", "pecah")):
        return "kartu_keluarga"
    if any(k in q for k in ("ikd", "digital", "qr")):
        return "ikd_digital"
    return "ktp_baru"


@tool
def cek_panduan_dokumen_adminduk(jenis_layanan: str) -> str:
    """Ambil checklist syarat dokumen, alur langkah pengurusan, estimasi waktu, dan biaya resmi.

    Gunakan tool ini saat pengguna menanyakan syarat, prosedur, atau cara mengurus:
    - KTP baru / e-KTP pemula ('ktp_baru')
    - Kartu Keluarga baru / perubahan ('kartu_keluarga')
    - Akta Kelahiran ('akta_kelahiran')
    - Pindah Domisili / SKPWNI ('pindah_domisili')
    - KTP Hilang atau Rusak ('ktp_hilang_rusak')
    - Aktivasi Identitas Kependudukan Digital ('ikd_digital')
    """
    items = load_panduan_dasar()
    if not items:
        return "Data panduan terstruktur tidak ditemukan."

    target_key = _match_service_key(jenis_layanan)
    matched = next((x for x in items if x.get("service_key") == target_key), items[0])

    syarat_lines = "\n".join(f"- {s}" for s in matched.get("syarat", []))
    alur_lines = "\n".join(
        f"{i}. {step}" for i, step in enumerate(matched.get("alur", []), start=1)
    )
    tips_lines = "\n".join(f"- {t}" for t in matched.get("tips", []))

    output = (
        f"Layanan: {matched.get('topic_category')}\n"
        f"Judul: {matched.get('title')}\n\n"
        f"Persyaratan Dokumen:\n{syarat_lines}\n\n"
        f"Alur Pengurusan:\n{alur_lines}\n\n"
        f"Estimasi Waktu: {matched.get('estimasi_waktu', '-')}\n"
        f"Biaya Resmi: {matched.get('biaya', 'GRATIS (Rp 0)')}\n"
    )
    if tips_lines:
        output += f"\nTips Penting:\n{tips_lines}\n"
    return output
