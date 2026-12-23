"""Optional Google Gemini LLM client for query rewriting, compression, and grounded QA.

Note: Never passes deprecated sampling parameters (temperature, top_p, top_k)
so it stays fully compatible with Gemini 3.5 Flash-Lite and newer models.
"""
from __future__ import annotations

import re
from typing import Any

from config.settings import DEFAULT_LLM_MODEL, get_api_key


def is_gemini_configured(api_key: str | None = None) -> bool:
    """Return True if a non-placeholder Gemini API key is available."""
    return get_api_key(api_key) is not None


def get_gemini_llm(api_key: str | None = None, model: str | None = None) -> Any:
    """Instantiate ChatGoogleGenerativeAI safely without deprecated sampling params."""
    resolved_key = get_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "Google Gemini API key is not configured. Add GOOGLE_API_KEY to .env "
            "or enter it in the sidebar."
        )
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai is not installed. Run: pip install langchain-google-genai"
        ) from exc

    return ChatGoogleGenerativeAI(
        model=model or DEFAULT_LLM_MODEL,
        google_api_key=resolved_key,
    )


def _extract_text(response: Any) -> str:
    """Normalize LangChain AIMessage content (string or list of blocks) to plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def generate_alternative_queries(
    query: str,
    num_queries: int = 3,
    api_key: str | None = None,
    model: str | None = None,
) -> list[str]:
    """Use Gemini to rewrite a user query into multiple diverse search queries."""
    llm = get_gemini_llm(api_key=api_key, model=model)
    prompt = (
        f"You are an information retrieval assistant. Rewrite the user question into "
        f"{num_queries} distinct alternative search queries that capture different phrasing, "
        f"synonyms, and specific terminology to improve document retrieval recall.\n"
        f"Output ONLY the {num_queries} queries, one per line, with no numbering, bullets, or commentary.\n\n"
        f"Original question: {query}"
    )
    raw = _extract_text(llm.invoke(prompt))
    lines: list[str] = []
    seen = {query.strip().lower()}
    for line in raw.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip("'")
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            lines.append(cleaned)
        if len(lines) >= num_queries:
            break
    return lines


def extract_relevant_sentences_llm(
    query: str,
    passage: str,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Use Gemini to extract only verbatim relevant portions of a passage for a query."""
    llm = get_gemini_llm(api_key=api_key, model=model)
    prompt = (
        "Given the following question and context passage, extract ONLY the parts of the context "
        "that are directly relevant to answering the question.\n"
        "Preserve the exact wording from the context. Do NOT answer the question or add new facts. "
        "If nothing in the context is relevant, respond with exactly: NO_OUTPUT\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{passage}\n\n"
        "Relevant extract:"
    )
    extracted = _extract_text(llm.invoke(prompt))
    if not extracted or "NO_OUTPUT" in extracted.upper():
        return ""
    return extracted


def generate_grounded_answer(
    query: str,
    contexts: list[dict[str, str]],
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate a concise, citation-aware answer strictly grounded in retrieved chunks."""
    if not contexts:
        return "No document chunks were retrieved, so I cannot answer this question from the corpus."

    llm = get_gemini_llm(api_key=api_key, model=model)
    formatted_chunks = []
    for idx, item in enumerate(contexts, start=1):
        source = item.get("source", "unknown")
        chunk_id = item.get("chunk_id", f"chunk-{idx}")
        text = item.get("content", "")
        formatted_chunks.append(f"[{idx}] Source: {source} ({chunk_id})\n{text}")

    context_block = "\n\n---\n\n".join(formatted_chunks)
    prompt = (
        "You are a helpful document QA assistant. Answer the user's question using ONLY the "
        "provided retrieved context chunks. Cite sources inline using bracket numbers like [1] or [2]. "
        "If the context does not contain enough information to answer, clearly state that.\n\n"
        f"Retrieved Context:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return _extract_text(llm.invoke(prompt))
