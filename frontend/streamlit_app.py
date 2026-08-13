"""
frontend/streamlit_app.py
─────────────────────────
Exam Buddy – Universal AI Study Assistant UI

Modes:
  1. 💬 Study Chat — ChatGPT-style Q&A over lecture slides (.pptx), notes (.docx), books (.pdf)
  2. 📝 Practice Quiz Generator — Interactive MCQs with score tracking & explanations
  3. 🎴 Flashcard Deck — Concept / Definition flip cards for active recall
  4. 📄 Study Guide Generator — Structured chapter summaries & key takeaways
"""
from __future__ import annotations

import io
import json
import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Streamlit Page Config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Exam Buddy — AI Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS (Exam Buddy Dark Theme)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #0d0d12;
    color: #ececf1;
}

[data-testid="stSidebar"] {
    background-color: #171721;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

/* Flashcard styling */
.flashcard-box {
    background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
    border: 1px solid #7c3aed;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    min-height: 180px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.15);
    margin-bottom: 1rem;
}
.flashcard-category {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #a78bfa;
    margin-bottom: 0.5rem;
}
.flashcard-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff;
}
.flashcard-desc {
    font-size: 0.95rem;
    color: #cbd5e1;
    line-height: 1.5;
}

/* Quiz Card */
.quiz-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}
.quiz-q {
    font-size: 1rem;
    font-weight: 600;
    color: #f3f4f6;
    margin-bottom: 0.8rem;
}

/* Badges */
.doc-pill {
    display: inline-flex;
    align-items: center;
    background: rgba(124, 58, 237, 0.15);
    border: 1px solid rgba(124, 58, 237, 0.4);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 0.82rem;
    color: #c4b5fd;
    margin-bottom: 0.8rem;
}

.src-chip {
    display: inline-block;
    background: #1e1e2d;
    border: 1px solid #33334d;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.78rem;
    color: #a0a0c0;
    margin: 3px 3px 3px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────────────────────────────────────

if "api_base" not in st.session_state:
    st.session_state.api_base = "http://localhost:8000/api/v1"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "attached_docs" not in st.session_state:
    st.session_state.attached_docs = {}  # doc_id -> filename
if "top_k" not in st.session_state:
    st.session_state.top_k = 5
if "alpha" not in st.session_state:
    st.session_state.alpha = 0.5


def api_url(path: str) -> str:
    return f"{st.session_state.api_base}{path}"


def health_url() -> str:
    return st.session_state.api_base.replace("/api/v1", "/health")


def sync_documents_from_server() -> None:
    """Sync list of ingested documents stored in backend ChromaDB."""
    try:
        r = requests.get(api_url("/query/documents"), timeout=3)
        if r.status_code == 200:
            docs = r.json().get("documents", [])
            for d in docs:
                st.session_state.attached_docs[d["doc_id"]] = d.get("original_filename", d["doc_id"])
    except Exception:
        pass


def process_upload(file_obj) -> bool:
    """Helper to upload and ingest a file (with duplicate detection)."""
    try:
        resp = requests.post(
            api_url("/ingest"),
            files={"file": (file_obj.name, file_obj.getvalue(), file_obj.type)},
            timeout=120,
        )
        if resp.status_code == 200:
            data = resp.json()
            doc_id = data["doc_id"]
            filename = data["original_filename"]
            st.session_state.attached_docs[doc_id] = filename
            
            preview = data.get("content_preview", "")
            if "Duplicate file reused" in preview or "Duplicate" in preview:
                st.info(f"ℹ️ **{filename}** is already uploaded & indexed. Reusing existing document (ID: `{doc_id}`).")
            else:
                st.success(f"✅ Ingested: **{filename}** ({data.get('chunks_count', 0)} chunks)")
            return True
        else:
            st.error(f"Ingest failed: {resp.text[:200]}")
    except Exception as exc:
        st.error(f"Upload error: {exc}")
    return False


# Auto-sync documents on initialization
sync_documents_from_server()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: Navigation & Controls
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🎓 **Exam Buddy**")
    st.caption("Universal All-Subject AI Study Assistant")

    mode = st.radio(
        "Study Mode",
        ["💬 Study Chat", "📝 Practice Quiz", "🎴 Flashcards", "📄 Study Guide"],
        label_visibility="collapsed",
    )

    st.divider()

    # Active Documents List & Selection in Sidebar
    st.markdown("#### 📄 **Study Materials**")
    if st.session_state.attached_docs:
        for doc_id, filename in list(st.session_state.attached_docs.items()):
            col_name, col_del = st.columns([4, 1])
            col_name.caption(f"📄 {filename}")
            if col_del.button("❌", key=f"del_{doc_id}", help="Remove material"):
                try:
                    requests.delete(api_url(f"/query/documents/{doc_id}"), timeout=10)
                except Exception:
                    pass
                del st.session_state.attached_docs[doc_id]
                st.rerun()

        st.markdown("##### 🎯 **Target File Selection**")
        doc_options = {"all": "📚 All Uploaded Materials"}
        doc_options.update(st.session_state.attached_docs)

        st.selectbox(
            "Target file for queries & generation:",
            options=list(doc_options.keys()),
            format_func=lambda k: doc_options[k],
            key="global_material_target",
            help="Choose a specific uploaded file to focus on, or select All Materials."
        )
    else:
        st.caption("*No study materials uploaded yet. Attach files below to enable context Q&A.*")

    st.divider()

    # System Settings
    with st.expander("⚙️ **Settings & Status**", expanded=False):
        try:
            h = requests.get(health_url(), timeout=2).json()
            ollama_status = "🟢 Online" if h.get("ollama", {}).get("available") else "🔴 Offline"
            st.caption(f"**Ollama:** {ollama_status}")
            st.caption(f"**LLM Model:** `{h.get('ollama',{}).get('llm_model','qwen2.5-coder:7b')}`")
        except Exception:
            st.caption("**API Server:** 🔴 Unreachable")

        st.session_state.top_k = st.slider("Retrieval Top-K", 1, 15, st.session_state.top_k)
        st.session_state.alpha = st.slider("Hybrid Search Alpha (0=BM25, 1=Semantic)", 0.0, 1.0, st.session_state.alpha, 0.1)


# Helper function to get target doc IDs
def get_selected_doc_ids(override_target: Optional[str] = None) -> Optional[List[str]]:
    target = override_target or st.session_state.get("global_material_target", "all")
    if not st.session_state.attached_docs:
        return None
    if target == "all":
        return list(st.session_state.attached_docs.keys())
    elif target in st.session_state.attached_docs:
        return [target]
    return list(st.session_state.attached_docs.keys())


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1: Study Chat (Conversational RAG)
# ─────────────────────────────────────────────────────────────────────────────

if mode == "💬 Study Chat":
    selected_target = st.session_state.get("global_material_target", "all")
    if st.session_state.attached_docs:
        if selected_target == "all":
            docs_str = f"All Uploaded Materials ({len(st.session_state.attached_docs)} files)"
        else:
            docs_str = st.session_state.attached_docs.get(selected_target, selected_target)
        st.markdown(f'<div class="doc-pill">🎯 Active Material Target: {docs_str}</div>', unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown("<h2 style='text-align: center; margin-top: 1.5rem;'>🎓 Exam Buddy Chat</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #9ca3af;'>Ask study questions on ANY subject or attach lecture slides (.pptx), notes (.docx), or textbooks (.pdf).</p>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("💡 Summarize key takeaways from my materials", use_container_width=True):
                st.session_state._pending_prompt = "Summarize the key takeaways and main concepts from my study materials."
                st.rerun()
            if st.button("🔍 Explain core formulas & definitions", use_container_width=True):
                st.session_state._pending_prompt = "List and explain all key formulas, equations, and core definitions."
                st.rerun()

        with col2:
            if st.button("💬 Ask a general study question", use_container_width=True):
                st.session_state._pending_prompt = "Hello Exam Buddy! What key study strategies should I use for revision?"
                st.rerun()
            if st.button("⚡ Find exam requirements & deadlines", use_container_width=True):
                st.session_state._pending_prompt = "Find any dates, deadlines, or exam requirements in the document."
                st.rerun()

    # Render Chat Thread
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                meta = msg["meta"]
                sources = meta.get("sources", [])
                if sources:
                    with st.expander("🔍 **Slide & Page Sources**"):
                        for s in sources:
                            st.markdown(
                                f"<span class='src-chip'>📄 {s['doc_filename']} (pages/slides {s['page_range'][0]}–{s['page_range'][1]})</span>",
                                unsafe_allow_html=True,
                            )
                            st.caption(s.get("excerpt", "")[:250] + "...")

    # Attachment & Prompt Bar
    col_attach, col_status = st.columns([1, 4])
    with col_attach:
        with st.popover("📎 Attach Material", use_container_width=True):
            st.markdown("##### 📎 Upload Study Material")
            in_chat_file = st.file_uploader(
                "PDF, PPTX, DOCX, PNG, JPG",
                type=["pdf", "pptx", "docx", "png", "jpg", "jpeg"],
                key="chat_uploader",
            )
            if in_chat_file:
                if process_upload(in_chat_file):
                    st.rerun()

    with col_status:
        if st.session_state.attached_docs:
            st.caption(f"📄 **Loaded:** `{', '.join(st.session_state.attached_docs.values())}`")

    user_query = st.chat_input("Ask Exam Buddy about your slides, notes, or study topics...")

    if getattr(st.session_state, "_pending_prompt", None):
        user_query = st.session_state._pending_prompt
        del st.session_state._pending_prompt

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Exam Buddy is analyzing study materials..."):
                doc_ids = get_selected_doc_ids()
                payload = {
                    "question": user_query,
                    "doc_ids": doc_ids,
                    "top_k": st.session_state.top_k,
                    "alpha": st.session_state.alpha,
                    "stream": False,
                }
                try:
                    resp = requests.post(api_url("/query"), json=payload, timeout=60)
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data.get("answer", "No answer generated.")
                        st.markdown(answer)

                        sources = data.get("sources", [])
                        if sources:
                            with st.expander("🔍 **Slide & Page Sources**"):
                                for s in sources:
                                    st.markdown(
                                        f"<span class='src-chip'>📄 {s['doc_filename']} (pages/slides {s['page_range'][0]}–{s['page_range'][1]})</span>",
                                        unsafe_allow_html=True,
                                    )
                                    st.caption(s.get("excerpt", "")[:250] + "...")

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "meta": data,
                        })
                    else:
                        st.error(f"Error ({resp.status_code}): {resp.text}")
                except requests.exceptions.Timeout:
                    st.warning("⏱️ **Request Timed Out**: The LLM model took longer than expected to respond. If Ollama is cold-starting or loading weights into VRAM, please try asking again in a few seconds!")
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2: Practice Quiz Generator
# ─────────────────────────────────────────────────────────────────────────────

elif mode == "📝 Practice Quiz":
    st.title("📝 Practice Quiz Generator")
    st.caption("Generate custom multiple-choice practice tests on ANY subject or uploaded document.")

    col_q1, col_q2, col_q3 = st.columns([2, 1, 1])
    with col_q1:
        quiz_source_option = st.radio(
            "Quiz Source",
            ["🎯 Custom Subject / Topic Input", "📄 Selected Uploaded Material", "🔀 Combined"],
            index=1 if st.session_state.attached_docs else 0,
            horizontal=True,
        )
    with col_q2:
        num_q = st.number_input("Questions", min_value=1, max_value=15, value=5)
    with col_q3:
        quiz_diff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)

    # Document Selection for Quiz
    selected_quiz_doc_id = None
    if quiz_source_option in ("📄 Selected Uploaded Material", "🔀 Combined"):
        if st.session_state.attached_docs:
            q_options = {"all": "📚 All Uploaded Materials"}
            q_options.update(st.session_state.attached_docs)
            chosen_file_key = st.selectbox(
                "Select specific material for quiz:",
                options=list(q_options.keys()),
                format_func=lambda k: q_options[k],
                key="quiz_specific_doc",
            )
            selected_quiz_doc_id = None if chosen_file_key == "all" else [chosen_file_key]
        else:
            st.warning("⚠️ No materials uploaded yet. Please attach files in sidebar or switch to Custom Subject mode.")

    quiz_topic = st.text_input(
        "🎯 Enter Subject / Topic / Chapter for Quiz",
        placeholder="e.g. Cell Biology, Microeconomics, World History, Data Structures, General Physics",
        help="Enter any subject or topic you want to test yourself on!",
    )

    if st.button("🚀 Generate Practice Quiz", type="primary", use_container_width=True):
        if quiz_source_option == "🎯 Custom Subject / Topic Input":
            doc_ids = None
        else:
            doc_ids = selected_quiz_doc_id or get_selected_doc_ids()

        target_topic = quiz_topic.strip() if quiz_topic else ("General Study Topics" if not doc_ids else None)

        with st.spinner("Creating custom practice questions & answer explanations..."):
                try:
                    resp = requests.post(
                        api_url("/study/quiz"),
                        json={
                            "doc_ids": doc_ids,
                            "num_questions": num_q,
                            "topic": target_topic,
                            "difficulty": quiz_diff,
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        st.session_state.quiz_data = resp.json()
                        st.session_state.quiz_answers = {}
                    else:
                        st.error(f"Quiz generation error: {resp.text}")
                except requests.exceptions.Timeout:
                    st.warning("⏱️ **Request Timed Out**: The LLM model took longer than expected to generate questions. Please try again or check if Ollama is running.")
                except Exception as exc:
                    st.error(f"Failed to generate quiz: {exc}")

    if getattr(st.session_state, "quiz_data", None):
        data = st.session_state.quiz_data
        st.subheader(f"Quiz: {data['topic']} ({data['total_questions']} Questions)")

        score = 0
        submitted = st.button("📊 Submit & Grade Quiz", type="secondary")

        for q in data["questions"]:
            with st.container():
                st.markdown(f'<div class="quiz-box"><p class="quiz-q">Q{q["id"]}: {q["question"]}</p>', unsafe_allow_html=True)
                choice = st.radio(
                    f"Select answer for Q{q['id']}",
                    options=q["options"],
                    key=f"q_{q['id']}",
                    label_visibility="collapsed",
                )
                if submitted:
                    user_letter = choice[0] if choice else ""
                    if user_letter == q["correct_answer"]:
                        st.success(f"✅ Correct! Answer is {q['correct_answer']}")
                        score += 1
                    else:
                        st.error(f"❌ Incorrect. Your answer: {user_letter} | Correct: {q['correct_answer']}")
                    st.info(f"💡 **Explanation:** {q['explanation']}")
                st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            percent = (score / len(data["questions"])) * 100
            st.balloons() if percent >= 80 else None
            st.metric("Final Score", f"{score}/{len(data['questions'])} ({percent:.0f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 3: Interactive Flashcards
# ─────────────────────────────────────────────────────────────────────────────

elif mode == "🎴 Flashcards":
    st.title("🎴 Interactive Flashcard Deck")
    st.caption("Master key concepts, definitions, and formulas with AI-generated flip cards on any topic or document.")

    col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
    with col_f1:
        flash_source_option = st.radio(
            "Flashcard Source",
            ["🎯 Custom Subject / Topic Input", "📄 Selected Uploaded Material", "🔀 Combined"],
            index=1 if st.session_state.attached_docs else 0,
            horizontal=True,
        )
    with col_f2:
        num_cards = st.number_input("Number of Cards", min_value=3, max_value=20, value=8)
    with col_f3:
        flash_diff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key="flash_diff")

    # Document Selection for Flashcards
    selected_flash_doc_id = None
    if flash_source_option in ("📄 Selected Uploaded Material", "🔀 Combined"):
        if st.session_state.attached_docs:
            f_options = {"all": "📚 All Uploaded Materials"}
            f_options.update(st.session_state.attached_docs)
            chosen_file_key = st.selectbox(
                "Select specific material for flashcards:",
                options=list(f_options.keys()),
                format_func=lambda k: f_options[k],
                key="flash_specific_doc",
            )
            selected_flash_doc_id = None if chosen_file_key == "all" else [chosen_file_key]
        else:
            st.warning("⚠️ No materials uploaded yet. Please attach files in sidebar or switch to Custom Subject mode.")

    flash_topic = st.text_input(
        "🎯 Enter Subject / Topic for Flashcards",
        placeholder="e.g. Organic Chemistry, Key Vocabulary, Cell Biology, Microeconomics",
    )

    if st.button("🎴 Create Flashcard Deck", type="primary", use_container_width=True):
        if flash_source_option == "🎯 Custom Subject / Topic Input":
            doc_ids = None
        else:
            doc_ids = selected_flash_doc_id or get_selected_doc_ids()

        target_topic = flash_topic.strip() if flash_topic else ("Key Concepts" if not doc_ids else None)

        with st.spinner("Generating custom flashcard deck..."):
                try:
                    resp = requests.post(
                        api_url("/study/flashcards"),
                        json={
                            "doc_ids": doc_ids,
                            "num_cards": num_cards,
                            "topic": target_topic,
                            "difficulty": flash_diff,
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        st.session_state.flashcards_data = resp.json()
                        st.session_state.card_idx = 0
                        st.session_state.show_back = False
                    else:
                        st.error(f"Flashcard error: {resp.text}")
                except requests.exceptions.Timeout:
                    st.warning("⏱️ **Request Timed Out**: The LLM model took longer than expected to generate flashcards. Please try again or check if Ollama is running.")
                except Exception as exc:
                    st.error(f"Failed to generate flashcards: {exc}")

    if getattr(st.session_state, "flashcards_data", None):
        cards = st.session_state.flashcards_data["cards"]
        idx = st.session_state.get("card_idx", 0)
        show_back = st.session_state.get("show_back", False)

        current = cards[idx]

        st.caption(f"Card {idx + 1} of {len(cards)} — Category: {current.get('category', 'General')}")

        # Render Flashcard
        if not show_back:
            st.markdown(
                f'<div class="flashcard-box">'
                f'<p class="flashcard-category">CONCEPT / QUESTION</p>'
                f'<p class="flashcard-title">{current["concept"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="flashcard-box" style="border-color:#10b981;">'
                f'<p class="flashcard-category" style="color:#34d399;">DEFINITION / ANSWER</p>'
                f'<p class="flashcard-desc">{current["definition"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        col_prev, col_flip, col_next = st.columns([1, 2, 1])
        with col_prev:
            if st.button("⬅️ Previous", disabled=(idx == 0), use_container_width=True):
                st.session_state.card_idx -= 1
                st.session_state.show_back = False
                st.rerun()

        with col_flip:
            if st.button("🔄 Flip Card", use_container_width=True, type="primary"):
                st.session_state.show_back = not show_back
                st.rerun()

        with col_next:
            if st.button("Next ➡️", disabled=(idx == len(cards) - 1), use_container_width=True):
                st.session_state.card_idx += 1
                st.session_state.show_back = False
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MODE 4: Study Guide Generator
# ─────────────────────────────────────────────────────────────────────────────

elif mode == "📄 Study Guide":
    st.title("📄 Executive Study Guide Generator")
    st.caption("Generate structured chapter summaries, key terminology tables, and main takeaways on any topic or document.")

    col_g1, col_g2 = st.columns([3, 1])
    with col_g1:
        guide_source_option = st.radio(
            "Study Guide Source",
            ["🎯 Custom Subject / Topic Input", "📄 Selected Uploaded Material", "🔀 Combined"],
            index=1 if st.session_state.attached_docs else 0,
            horizontal=True,
        )
    with col_g2:
        guide_diff = st.selectbox("Level", ["Easy", "Medium", "Hard"], index=1, key="guide_diff")

    # Document Selection for Study Guide
    selected_guide_doc_id = None
    if guide_source_option in ("📄 Selected Uploaded Material", "🔀 Combined"):
        if st.session_state.attached_docs:
            g_options = {"all": "📚 All Uploaded Materials"}
            g_options.update(st.session_state.attached_docs)
            chosen_file_key = st.selectbox(
                "Select specific material for study guide:",
                options=list(g_options.keys()),
                format_func=lambda k: g_options[k],
                key="guide_specific_doc",
            )
            selected_guide_doc_id = None if chosen_file_key == "all" else [chosen_file_key]
        else:
            st.warning("⚠️ No materials uploaded yet. Please attach files in sidebar or switch to Custom Subject mode.")

    guide_topic = st.text_input(
        "🎯 Enter Subject / Topic / Chapter for Study Guide",
        placeholder="e.g. Chapter 4: Photosynthesis, Macroeconomics, Modern World History",
    )

    if st.button("📄 Generate Study Guide", type="primary", use_container_width=True):
        if guide_source_option == "🎯 Custom Subject / Topic Input":
            doc_ids = None
        else:
            doc_ids = selected_guide_doc_id or get_selected_doc_ids()

        target_topic = guide_topic.strip() if guide_topic else ("Revision Guide" if not doc_ids else None)

        with st.spinner("Synthesizing study guide..."):
                try:
                    resp = requests.post(
                        api_url("/study/guide"),
                        json={
                            "doc_ids": doc_ids,
                            "topic": target_topic,
                            "difficulty": guide_diff,
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        st.session_state.guide_data = resp.json()
                    else:
                        st.error(f"Study guide error: {resp.text}")
                except requests.exceptions.Timeout:
                    st.warning("⏱️ **Request Timed Out**: The LLM model took longer than expected to synthesize the study guide. Please try again or check if Ollama is running.")
                except Exception as exc:
                    st.error(f"Failed to generate study guide: {exc}")

    if getattr(st.session_state, "guide_data", None):
        g = st.session_state.guide_data
        st.divider()
        st.subheader(f"📘 {g['title']}")
        st.markdown(f"**Summary:** {g['summary']}")

        st.markdown("#### 🔑 Key Terms & Definitions")
        for term in g.get("key_terms", []):
            st.markdown(f"- **{term.get('term', '')}**: {term.get('definition', '')}")

        st.markdown("#### 💡 Important Takeaways")
        for takeaway in g.get("important_takeaways", []):
            st.markdown(f"- ✅ {takeaway}")

        st.markdown("#### 📝 Recommended Discussion & Essay Prompts")
        for prompt in g.get("practice_prompts", []):
            st.markdown(f"- ❓ {prompt}")
