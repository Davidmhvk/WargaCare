"""Aplikasi Streamlit WargaCare: Chatbot Informasi Administrasi Kependudukan Indonesia."""

from __future__ import annotations

import streamlit as st

from src.analytics import (
    extract_top_tfidf_keywords,
    get_corpus_summary,
    get_domain_distribution,
    get_topic_distribution,
    load_articles_df,
    search_articles_by_keyword,
)
from src.config import get_gemini_api_key
from src.knowledge import WargaCareKnowledgeBase
from src.llm_service import generate_wargacare_response
from src.tools import load_panduan_dasar

st.set_page_config(
    page_title="WargaCare — Chatbot Adminduk Indonesia",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)

QUICK_QUESTIONS: list[tuple[str, str]] = [
    ("🪪 Buat KTP Baru", "Apa saja syarat dan cara membuat KTP elektronik (e-KTP) pemula?"),
    ("👨‍👩‍👧‍👦 Syarat Kartu Keluarga", "Bagaimana syarat membuat Kartu Keluarga (KK) baru atau tambah anggota?"),
    ("👶 Akta Kelahiran", "Bagaimana cara mengurus Akta Kelahiran anak di Dukcapil dan apakah gratis?"),
    ("🚚 Pindah Domisili", "Bagaimana prosedur pindah domisili antar kota/kabupaten dan cara urus SKPWNI?"),
    ("🆘 KTP Hilang / Rusak", "Apa yang harus dilakukan jika KTP saya hilang atau rusak?"),
]


@st.cache_resource
def get_knowledge_base() -> WargaCareKnowledgeBase:
    """Inisialisasi dan cache indeks TF-IDF WargaCare."""
    return WargaCareKnowledgeBase()


@st.cache_data(ttl=300)
def get_articles_dataframe():
    """Muat dataset artikel hasil scraping."""
    return load_articles_df()


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **WargaCare**, asisten informasi layanan **Administrasi Kependudukan (Adminduk) Indonesia**.\n\n"
                    "Silakan tanyakan syarat, alur pengurusan, atau solusi kendala terkait:\n"
                    "- **Pembuatan KTP-el (e-KTP) Baru / Pemula**\n"
                    "- **Kartu Keluarga (KK)**\n"
                    "- **Akta Kelahiran**\n"
                    "- **Pindah Domisili (Dalam/Antar Daerah & SKPWNI)**\n"
                    "- **KTP Hilang atau Rusak** & **Aktivasi IKD**\n\n"
                    "Anda juga bisa klik tombol **Contoh Pertanyaan Cepat** di sidebar kiri."
                ),
                "sources": [],
                "model_used": "",
            }
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sources_expander(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sumber Berita & Portal Rujukan ({len(sources)} artikel)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            title = src.get("title", "Artikel Rujukan")
            domain = src.get("source_domain", "-")
            topic = src.get("topic_category", "-")
            score = src.get("score", 0.0)
            url = src.get("url", "")
            st.markdown(
                f"**{idx}. [{title}]({url})**  \n"
                f"Media: `{domain}` • Topik: `{topic}` • Skor Relevansi TF-IDF: `{score:.4f}`"
            )


def process_chat_query(prompt: str, kb: WargaCareKnowledgeBase) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    history_for_llm = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]
    result = generate_wargacare_response(
        user_query=prompt,
        kb=kb,
        chat_history=history_for_llm,
        top_k=4,
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
            "model_used": result.get("model_used", ""),
        }
    )


def main() -> None:
    init_session_state()
    kb = get_knowledge_base()
    df_articles = get_articles_dataframe()
    summary = get_corpus_summary(df_articles)
    api_key = get_gemini_api_key()

    # Sidebar
    with st.sidebar:
        st.title("🪪 WargaCare")
        st.caption("Asisten Layanan Administrasi Kependudukan Indonesia")

        if api_key:
            st.success("API Key Gemini: Terhubung", icon="✅")
        else:
            st.warning("API Key Gemini: Belum terkonfigurasi", icon="⚠️")

        st.divider()
        st.subheader("📊 Statistik Korpus Scraping")
        col1, col2 = st.columns(2)
        col1.metric("Artikel", summary["total_articles"])
        col2.metric("Chunk RAG", summary["total_chunks"])
        st.caption(
            f"Media unik: **{summary['unique_domains']}** • "
            f"Rata-rata kata: **{summary['avg_word_count']}**"
        )

        st.divider()
        st.subheader("⚡ Contoh Pertanyaan Cepat")
        for label, question in QUICK_QUESTIONS:
            if st.button(label, use_container_width=True):
                st.session_state.pending_prompt = question

        st.divider()
        if st.button("🔄 Reset Percakapan", use_container_width=True):
            st.session_state.messages = st.session_state.messages[:1]
            st.session_state.pending_prompt = None
            st.rerun()

    st.header("WargaCare — Chatbot Informasi Adminduk & Layanan Publik")
    st.caption(
        "Berbasis Web Scraping Berita & Portal Layanan Publik Indonesia • "
        "TF-IDF Retrieval (RAG) • LangChain + Gemini Tool Calling"
    )

    tab_chat, tab_guide, tab_eda = st.tabs(
        [
            "💬 Chat WargaCare",
            "📋 Panduan Cepat 5 Layanan",
            "📈 Eksplorasi Data Berita (Sains Data EDA)",
        ]
    )

    # Tab 1: Chat WargaCare
    with tab_chat:
        if st.session_state.pending_prompt:
            queued = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            with st.spinner("Mencari referensi berita & menyusun jawaban..."):
                process_chat_query(queued, kb)

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_sources_expander(msg["sources"])
                if msg["role"] == "assistant" and msg.get("model_used"):
                    st.caption(f"Model: `{msg['model_used']}`")

        user_input = st.chat_input(
            "Tanyakan syarat KTP, KK, Akta Kelahiran, Pindah Domisili, atau KTP Hilang/Rusak..."
        )
        if user_input:
            with st.chat_message("user"):
                st.markdown(user_input)
            with st.chat_message("assistant"):
                with st.spinner("Mencari referensi berita & menyusun jawaban..."):
                    process_chat_query(user_input, kb)
                latest = st.session_state.messages[-1]
                st.markdown(latest["content"])
                if latest.get("sources"):
                    render_sources_expander(latest["sources"])
                if latest.get("model_used"):
                    st.caption(f"Model: `{latest['model_used']}`")

    # Tab 2: Panduan Cepat 5 Layanan
    with tab_guide:
        st.subheader("Panduan Interaktif Layanan Utama Adminduk")
        st.write(
            "Pilih topik layanan di bawah ini untuk melihat checklist persyaratan, alur pengurusan, estimasi waktu, dan biaya resmi."
        )
        panduan_list = load_panduan_dasar()
        if not panduan_list:
            st.info("Data panduan dasar belum tersedia.")
        else:
            topic_options = [item["topic_category"] for item in panduan_list]
            selected_topic = st.selectbox("Pilih Layanan Kependudukan:", topic_options)
            selected_item = next(
                (item for item in panduan_list if item["topic_category"] == selected_topic),
                panduan_list[0],
            )

            st.markdown(f"### {selected_item['title']}")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### ✅ Persyaratan Dokumen")
                for s in selected_item.get("syarat", []):
                    st.markdown(f"- {s}")

            with c_right:
                st.markdown("#### 🪜 Alur Pengurusan")
                for idx, step in enumerate(selected_item.get("alur", []), start=1):
                    st.markdown(f"{idx}. {step}")

            m1, m2 = st.columns(2)
            m1.info(f"**⏱️ Estimasi Waktu:** {selected_item.get('estimasi_waktu', '-')}")
            m2.success(f"**💰 Biaya Resmi:** {selected_item.get('biaya', 'GRATIS (Rp 0)')}")

            if selected_item.get("tips"):
                st.markdown("#### 💡 Tips Penting")
                for tip in selected_item["tips"]:
                    st.markdown(f"- {tip}")

    # Tab 3: Eksplorasi Data Berita (Sains Data EDA)
    with tab_eda:
        st.subheader("Exploratory Data Analysis (EDA) Korpus Hasil Web Scraping")
        if df_articles.empty:
            st.warning(
                "Dataset `data/processed/articles_dataset.csv` belum ditemukan. "
                "Jalankan `python scripts/scrape_sources.py` terlebih dahulu."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Artikel", summary["total_articles"])
            m2.metric("Total Chunk RAG", summary["total_chunks"])
            m3.metric("Media Sumber Unik", summary["unique_domains"])
            m4.metric("Rata-rata Kata/Artikel", summary["avg_word_count"])

            st.caption(f"Terakhir di-scrape (UTC): `{summary['scraped_at']}`")
            st.divider()

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### Distribusi Artikel per Topik Layanan")
                topic_df = get_topic_distribution(df_articles)
                st.bar_chart(topic_df.set_index("Topik")["Jumlah Artikel"])

            with col_b:
                st.markdown("#### Top-10 Media / Portal Sumber")
                domain_df = get_domain_distribution(df_articles, top_n=10)
                st.bar_chart(domain_df.set_index("Media Sumber")["Jumlah Artikel"])

            st.divider()
            st.markdown("#### 🔑 Top-15 Kata Kunci TF-IDF Terpopuler")
            kw_df = extract_top_tfidf_keywords(df_articles, top_n=15)
            kw_c1, kw_c2 = st.columns([1, 1.3])
            with kw_c1:
                st.dataframe(kw_df, use_container_width=True, hide_index=True)
            with kw_c2:
                if not kw_df.empty:
                    st.bar_chart(kw_df.set_index("Kata Kunci")["Skor TF-IDF"])

            st.divider()
            st.markdown("#### 🔎 Cari Artikel Korpus Berdasarkan Kata Kunci TF-IDF")
            search_kw = st.text_input(
                "Masukkan kata kunci (contoh: skpwni, ktp hilang, akta kelahiran, ikd):",
                value="",
            )
            if search_kw.strip():
                filtered_df = search_articles_by_keyword(df_articles, search_kw)
                display_cols = [
                    "article_id",
                    "topic_category",
                    "title",
                    "source_domain",
                    "published_date",
                    "word_count",
                    "relevansi_tfidf",
                    "url",
                ]
            else:
                filtered_df = df_articles
                display_cols = [
                    "article_id",
                    "topic_category",
                    "title",
                    "source_domain",
                    "published_date",
                    "word_count",
                    "url",
                ]

            st.dataframe(
                filtered_df[display_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "url": st.column_config.LinkColumn("Link Artikel"),
                },
            )


if __name__ == "__main__":
    main()
