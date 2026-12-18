"""Integrasi LangChain Gemini + TF-IDF RAG + Tool Calling untuk WargaCare."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import PREFERRED_GEMINI_MODELS, get_gemini_api_key
from src.knowledge import WargaCareKnowledgeBase
from src.prompts import SYSTEM_PROMPT
from src.tools import cek_panduan_dokumen_adminduk


def _format_rag_context(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "Tidak ada kutipan artikel berita tambahan yang cocok."
    blocks: list[str] = []
    for idx, src in enumerate(sources, start=1):
        blocks.append(
            f"[Sumber {idx}] Judul: {src['title']}\n"
            f"Media: {src['source_domain']} | Topik: {src['topic_category']} | Skor TF-IDF: {src['score']}\n"
            f"URL: {src['url']}\n"
            f"Kutipan: {src['text']}"
        )
    return "\n\n".join(blocks)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _build_lc_history(chat_history: list[dict[str, str]]) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for msg in chat_history[-6:]:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def generate_wargacare_response(
    user_query: str,
    kb: WargaCareKnowledgeBase,
    chat_history: list[dict[str, str]] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Hasilkan jawaban terstruktur dari Gemini + RAG TF-IDF + Tool Calling."""
    retrieved_sources = kb.search(user_query, top_k=top_k, diverse_articles=True)
    rag_context = _format_rag_context(retrieved_sources)

    api_key = get_gemini_api_key()
    if not api_key:
        fallback_guide = cek_panduan_dokumen_adminduk.invoke({"jenis_layanan": user_query})
        return {
            "answer": (
                "⚠️ API Key Gemini belum terdeteksi di `.env` atau `st.secrets`. "
                "Berikut panduan terstruktur dari basis pengetahuan WargaCare:\n\n"
                f"{fallback_guide}"
            ),
            "sources": retrieved_sources,
            "model_used": "offline-fallback",
            "tool_used": "cek_panduan_dokumen_adminduk",
        }

    messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
    if chat_history:
        messages.extend(_build_lc_history(chat_history))

    augmented_user_msg = (
        f"Pertanyaan Warga:\n{user_query}\n\n"
        f"Konteks Artikel Berita & Portal Hasil Pencarian TF-IDF:\n{rag_context}"
    )
    messages.append(HumanMessage(content=augmented_user_msg))

    tools = [cek_panduan_dokumen_adminduk]
    tool_map = {"cek_panduan_dokumen_adminduk": cek_panduan_dokumen_adminduk}
    last_error = ""

    for model_name in PREFERRED_GEMINI_MODELS:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.2,
                timeout=30,
                max_retries=1,
            )
            llm_with_tools = llm.bind_tools(tools)
            ai_msg = llm_with_tools.invoke(messages)

            tool_used: str | None = None
            if getattr(ai_msg, "tool_calls", None):
                messages_with_tool = list(messages) + [ai_msg]
                for tc in ai_msg.tool_calls:
                    t_name = tc.get("name", "")
                    t_args = tc.get("args", {})
                    t_id = tc.get("id", "tool_call_1")
                    if t_name in tool_map:
                        tool_used = t_name
                        t_result = tool_map[t_name].invoke(t_args)
                        messages_with_tool.append(
                            ToolMessage(content=str(t_result), tool_call_id=t_id)
                        )
                final_msg = llm_with_tools.invoke(messages_with_tool)
                answer_text = _extract_text(final_msg.content).strip()
            else:
                answer_text = _extract_text(ai_msg.content).strip()

            if answer_text:
                return {
                    "answer": answer_text,
                    "sources": retrieved_sources,
                    "model_used": model_name,
                    "tool_used": tool_used,
                }
        except Exception as exc:
            last_error = str(exc)
            continue

    fallback_guide = cek_panduan_dokumen_adminduk.invoke({"jenis_layanan": user_query})
    return {
        "answer": (
            f"Maaf, layanan model Gemini sedang mengalami kendala sementara ({last_error[:160]}). "
            "Berikut panduan resmi dari basis data WargaCare:\n\n"
            f"{fallback_guide}"
        ),
        "sources": retrieved_sources,
        "model_used": "fallback-error",
        "tool_used": "cek_panduan_dokumen_adminduk",
    }
