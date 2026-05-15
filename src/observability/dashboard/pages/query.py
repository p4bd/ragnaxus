"""Minimal graphical entry for the existing RAG query flow."""

from __future__ import annotations

import asyncio
from typing import List

import streamlit as st

from src.core.settings import load_settings
from src.libs.llm.base_llm import Message
from src.libs.llm.llm_factory import LLMFactory
from src.mcp_server.tools.query_knowledge_hub import QueryKnowledgeHubTool
from src.observability.dashboard.services.data_service import DataService


def render() -> None:
    """Render the Query page."""
    st.header("Query")
    st.caption("Graphical entry for the existing knowledge-base query function.")

    try:
        collections = DataService().list_collections()
    except Exception as exc:
        st.error(f"Failed to load collections: {exc}")
        return

    if not collections:
        collections = ["default"]
    elif "default" in collections:
        collections = sorted(collections, key=lambda name: (name != "default", name))

    query = st.text_area(
        "Question",
        height=120,
        placeholder="Ask something about the ingested PDFs...",
        key="query_page_text",
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        collection = st.selectbox(
            "Collection",
            options=collections,
            index=0,
            key="query_page_collection",
        )
    with col2:
        top_k = st.number_input(
            "Top-K",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="query_page_top_k",
        )
    with col3:
        st.write("")
        st.write("")
        run_query = st.button("Run Query", type="primary", key="query_page_run")

    if not run_query:
        st.info("Enter a question and click `Run Query`.")
        return

    if not query.strip():
        st.warning("Query cannot be empty.")
        return

    tool = st.session_state.get("query_page_tool")
    if tool is None:
        tool = QueryKnowledgeHubTool()
        st.session_state["query_page_tool"] = tool

    with st.spinner("Running query..."):
        try:
            response = asyncio.run(
                tool.execute(
                    query=query.strip(),
                    top_k=int(top_k),
                    collection=collection,
                    source="dashboard",
                )
            )
        except Exception as exc:
            st.error(f"Query failed: {exc}")
            return

    answer = _generate_answer(query=query.strip(), response=response)

    st.subheader("Answer")
    if answer:
        st.markdown(answer)
    else:
        st.warning("Answer generation failed, showing raw retrieval results instead.")
        st.markdown(response.content)

    with st.expander("Retrieved Results", expanded=False):
        st.markdown(response.content)

    if response.metadata:
        with st.expander("Metadata", expanded=False):
            st.json(response.metadata)

    if response.citations:
        with st.expander(f"Sources ({len(response.citations)})", expanded=True):
            for citation in response.citations:
                data = citation.to_dict()
                label = f"[{data['index']}] `{data['source']}`"
                if data.get("page") is not None:
                    label += f" (p.{data['page']})"
                st.markdown(f"**{label}**")
                st.caption(f"score={data['score']}")
                if data.get("text_snippet"):
                    st.write(data["text_snippet"])
                if data.get("metadata"):
                    st.json(data["metadata"])


def _generate_answer(query: str, response: object) -> str:
    """Generate a natural-language answer from full retrieved context."""
    contexts = _build_answer_context(response)
    if not contexts:
        return ""

    prompt = "\n\n".join(contexts)
    messages = [
        Message(
            role="system",
            content=(
                "You are a helpful RAG assistant. Answer the user's question only using the "
                "retrieved context. Prefer extracting complete structured facts across adjacent "
                "sentences or paragraphs when the evidence is present. If the question specifies "
                "a year, do not answer with evidence from other years. Keep the answer clear, "
                "concise, and well-organized. If the context is insufficient, say so plainly."
            ),
        ),
        Message(
            role="user",
            content=(
                f"Question:\n{query}\n\n"
                f"Retrieved context:\n{prompt}\n\n"
                "Write a direct answer in Chinese when appropriate, then end with a short "
                "line like 'References: [1], [2]'."
            ),
        ),
    ]

    try:
        llm = st.session_state.get("query_page_llm")
        if llm is None:
            llm = LLMFactory.create(load_settings())
            st.session_state["query_page_llm"] = llm
        result = llm.chat(messages)
        return result.content.strip()
    except Exception:
        return ""


def _build_answer_context(response: object) -> List[str]:
    """Build answer context from full retrieval text, falling back to snippets."""
    metadata = getattr(response, "metadata", {}) or {}
    final_results = metadata.get("final_results") or []

    contexts: List[str] = []
    for idx, result in enumerate(final_results[:5], start=1):
        source = result.get("source") or "unknown"
        text = str(result.get("text") or "").strip()
        if not text:
            continue
        title = str(result.get("title") or "").strip()
        header = f"[{idx}] {source}"
        if title:
            header += f" | {title}"
        contexts.append(f"{header}\n{text}")

    if contexts:
        return contexts

    citations = getattr(response, "citations", None) or []
    for citation in citations[:5]:
        data = citation.to_dict()
        source = data.get("source", "unknown")
        page = data.get("page")
        snippet = data.get("text_snippet", "")
        source_label = f"{source} p.{page}" if page is not None else source
        contexts.append(f"[{data.get('index', '?')}] {source_label}\n{snippet}")

    return contexts
