import streamlit as st

from pdf_rag.services import documents as docs
from pdf_rag.services.chat import answer_question
from pdf_rag.services.comparator import compare_pdfs
from pdf_rag.services.summarizer import summarize_pdfs

CHAT, COMPARE, SUMMARIZE = "Chat with PDFs", "PDF Comparator", "Summarize PDFs"
FEATURES = {CHAT: "💬", COMPARE: "📑", SUMMARIZE: "📝"}
ALL_PDFS = "All PDFs"
HISTORY_LIMIT = 3

CUSTOM_CSS = """
<style>
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarResizeHandle"],
[data-testid="stHeaderActionElements"],
[data-testid="stChatMessageAvatar"],
[data-testid="chatAvatarIcon"],
.stHeadingAnchor, a.header-anchor { display: none !important; }
section[data-testid="stSidebar"] { width: 270px !important; min-width: 270px !important; }
.st-key-comparison_result h2 { font-size: 20px !important; }
</style>
"""

STATE_DEFAULTS = {
    "active_feature": None,
    "messages": [],
    "comparison": None,
    "summaries": {},
    "history": [],
}


def init_state():
    for key, default in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, default.copy() if hasattr(default, "copy") else default)


def reset_results():
    st.session_state.messages = []
    st.session_state.summaries = {}
    st.session_state.comparison = None


def add_history(activity: str, details):
    st.session_state.history.insert(0, {"type": activity, "details": details})
    del st.session_state.history[HISTORY_LIMIT:]


@st.dialog("📜 Recent History")
def show_history():
    if not st.session_state.history:
        st.info("No recent activities yet.")
    for item in st.session_state.history:
        with st.expander(item["type"]):
            details = item["details"]
            for detail in details if isinstance(details, list) else [details]:
                st.write(f"• {detail}")


def load_documents() -> list[dict]:
    try:
        return docs.list_documents()
    except Exception as error:
        st.error(f"Could not load PDFs: {error}")
        return []


# ---------------------------------------------------------------- sidebar


def render_sidebar(documents: list[dict]):
    pdf_names = [d["filename"] for d in documents]

    with st.sidebar:
        st.header("📁 Document Management")
        uploaded_files = st.file_uploader(
            "Upload PDF Documents", type=["pdf"], accept_multiple_files=True
        )

        if st.button("Process PDFs", width="stretch"):
            if not uploaded_files:
                st.warning("Please select PDF documents first.")
            for uploaded in uploaded_files or []:
                if uploaded.name in pdf_names:
                    st.info(f"{uploaded.name} is already uploaded.")
                    continue
                try:
                    with st.spinner(f"Processing {uploaded.name}..."):
                        result = docs.ingest_pdf(uploaded.name, uploaded.getvalue())
                    st.success(
                        f"{result.filename}: {result.total_pages} pages, "
                        f"{result.total_chunks} chunks"
                    )
                except Exception as error:
                    st.error(f"{uploaded.name}: {error}")
            st.rerun()

        st.divider()
        st.subheader("📂 Uploaded Documents")
        if not documents:
            st.info("No PDF documents uploaded yet.")
        for document in documents:
            status = "" if document["indexed"] else " · ⚠️ not indexed"
            st.write(document["filename"])
            st.caption(f"Size: {document['size_kb']} KB{status}")

        if any(not d["indexed"] for d in documents):
            if st.button("Index missing PDFs", width="stretch"):
                with st.spinner("Indexing..."):
                    try:
                        docs.index_missing_documents()
                    except Exception as error:
                        st.error(f"Indexing failed: {error}")
                st.rerun()

        st.divider()
        st.subheader("🗑️ Delete PDF")
        if not pdf_names:
            st.caption("No PDFs available for deletion.")
            return

        choice = st.selectbox(
            "Select PDF to delete", ["Select PDF", *pdf_names, "Delete All PDFs"]
        )
        if st.button("Delete Selected", width="stretch"):
            if choice == "Select PDF":
                st.warning("Please select a PDF.")
                return
            targets = pdf_names if choice == "Delete All PDFs" else [choice]
            try:
                for filename in targets:
                    docs.delete_document(filename)
                reset_results()
                st.rerun()
            except Exception as error:
                st.error(f"PDF deletion failed: {error}")


# ---------------------------------------------------------------- features


def render_feature_buttons():
    for column, (feature, icon) in zip(st.columns(len(FEATURES)), FEATURES.items()):
        is_active = st.session_state.active_feature == feature
        if column.button(
            f"{icon} {feature}",
            width="stretch",
            type="primary" if is_active else "secondary",
        ):
            st.session_state.active_feature = feature
            st.rerun()

    history_col, _ = st.columns([1, 5])
    if history_col.button("📜 History", width="stretch"):
        show_history()
    st.divider()


def render_sources(sources: list[dict]):
    if sources:
        st.markdown("**Sources**")
        for source in sources:
            page = source["page"] if source["page"] is not None else "?"
            st.caption(f"{source['filename']} — Page {page}")


def render_chat(pdf_names: list[str]):
    st.header("Chat with Your PDFs")
    selected_filename = None

    if pdf_names:
        selected = st.selectbox("Select a PDF for chatting", [ALL_PDFS, *pdf_names])
        selected_filename = None if selected == ALL_PDFS else selected
        st.caption(
            "Chat will search across all uploaded PDFs."
            if selected_filename is None
            else f"Chat will search only: {selected_filename}"
        )
    else:
        st.info("Upload and process PDFs to start chatting.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    question = st.chat_input(
        "Ask a question about the selected PDF or all PDFs...", disabled=not pdf_names
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            with st.spinner("Searching PDFs and generating answer..."):
                result = answer_question(question, selected_filename)
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            })
            add_history("Asked a question in Chat with PDFs", question)
            st.rerun()
        except Exception as error:
            st.error(f"Could not generate an answer: {error}")

    if st.session_state.messages and st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


def render_compare(pdf_names: list[str]):
    st.header("📑 PDF Comparison")
    st.caption("Compare two PDFs to find similarities and differences.")

    if len(pdf_names) < 2:
        st.info("Upload at least two PDFs to use the comparison feature.")
    else:
        col1, col2 = st.columns(2)
        pdf_1 = col1.selectbox("Select First PDF", pdf_names)
        pdf_2 = col2.selectbox("Select Second PDF", [n for n in pdf_names if n != pdf_1])

        if st.button("Compare PDFs"):
            try:
                with st.spinner("Comparing PDFs..."):
                    st.session_state.comparison = compare_pdfs(pdf_1, pdf_2)
                add_history("Compared PDFs", [pdf_1, pdf_2])
            except Exception as error:
                st.error(f"PDF comparison failed: {error}")

    comparison = st.session_state.comparison
    if comparison:
        st.subheader("Comparison Result")
        st.caption(f"{comparison['pdf_1']} ↔ {comparison['pdf_2']}")
        with st.container(key="comparison_result"):
            st.markdown(comparison["comparison"])
        if st.button("Clear Comparison"):
            st.session_state.comparison = None
            st.rerun()


def render_summarize(pdf_names: list[str]):
    st.header("📝 Summarize Uploaded PDFs")

    if not pdf_names:
        st.info("Upload and process PDFs before summarizing.")
        return

    selected = st.selectbox("Select a PDF to summarize", [ALL_PDFS, *pdf_names])
    if st.button("Summarize PDFs"):
        filenames = pdf_names if selected == ALL_PDFS else [selected]
        try:
            with st.spinner("Generating PDF summaries..."):
                st.session_state.summaries = summarize_pdfs(filenames)
            add_history("Summarized PDFs", filenames)
        except Exception as error:
            st.error(f"Summary generation failed: {error}")

    if st.session_state.summaries:
        for filename, summary in st.session_state.summaries.items():
            st.subheader(f"📑 {filename}")
            st.markdown(summary)
            st.divider()
        if st.button("Clear Summary"):
            st.session_state.summaries = {}
            st.rerun()


def main():
    st.set_page_config(page_title="Multi-PDF RAG Chatbot", page_icon="📚", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    st.title("📚 Multi-PDF RAG Chatbot")
    st.caption("Chat with, summarize and compare your PDFs")
    st.divider()

    documents = load_documents()
    pdf_names = [d["filename"] for d in documents]

    render_feature_buttons()
    render_sidebar(documents)

    feature = st.session_state.active_feature
    if feature == CHAT:
        render_chat(pdf_names)
    elif feature == COMPARE:
        render_compare(pdf_names)
    elif feature == SUMMARIZE:
        render_summarize(pdf_names)
    else:
        st.info("Choose a feature above to get started.")


main()
