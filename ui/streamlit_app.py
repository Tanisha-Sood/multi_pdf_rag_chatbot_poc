import os

import streamlit as st
from api_client import ApiClient, ApiError

API_URL = os.getenv("API_URL", "http://localhost:8000")

CHAT, COMPARE, SUMMARIZE, USAGE = "Chat with PDFs", "PDF Comparator", "Summarize PDFs", "Usage"
FEATURES = {CHAT: "💬", COMPARE: "📑", SUMMARIZE: "📝", USAGE: "📊"}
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
    "token": None,
    "email": None,
    "active_feature": None,
    "messages": [],
    "session_id": None,
    "comparison": None,
    "summaries": {},
    "history": [],
}


def init_state():
    for key, default in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, default.copy() if hasattr(default, "copy") else default)


def api() -> ApiClient:
    return ApiClient(API_URL, st.session_state.token)


def logout():
    for key in STATE_DEFAULTS:
        st.session_state.pop(key, None)
    init_state()


def call(action, error_prefix: str):
    """Run an API call; show the error and log out on an expired token."""
    try:
        return action()
    except ApiError as error:
        if error.status_code == 401 and st.session_state.token:
            logout()
            st.warning("Your session expired. Please log in again.")
            st.rerun()
        st.error(f"{error_prefix}: {error}")
        return None


def start_new_chat():
    st.session_state.session_id = None
    st.session_state.messages = []


def open_chat(session_id: str):
    messages = call(lambda: api().get_messages(session_id), "Could not load chat")
    if messages is not None:
        st.session_state.session_id = session_id
        st.session_state.messages = messages


def render_chat_sessions():
    st.subheader("💬 Chats")
    if st.button("➕ New chat", width="stretch"):
        start_new_chat()
        st.rerun()
    sessions = call(lambda: api().list_sessions(), "Could not load chats") or []
    for chat in sessions[:15]:
        is_open = chat["id"] == st.session_state.session_id
        title_col, delete_col = st.columns([5, 1])
        if title_col.button(
            chat["title"], key=f"chat_{chat['id']}", width="stretch",
            type="primary" if is_open else "tertiary",
        ):
            open_chat(chat["id"])
            st.rerun()
        if delete_col.button("✕", key=f"del_{chat['id']}", help="Delete chat"):
            call(lambda c=chat: api().delete_session(c["id"]), "Could not delete chat")
            if is_open:
                start_new_chat()
            st.rerun()
    st.divider()


def reset_results():
    st.session_state.session_id = None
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


# ---------------------------------------------------------------- login


def render_login():
    st.title("📚 Multi-PDF RAG Chatbot")
    st.caption("Log in to chat with, summarize and compare your PDFs")
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab, st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            token = call(lambda: ApiClient(API_URL).login(email, password), "Login failed")
            if token:
                st.session_state.token, st.session_state.email = token, email
                st.rerun()

    with register_tab, st.form("register"):
        email = st.text_input("Email", key="register_email")
        password = st.text_input("Password (min. 8 characters)", type="password", key="register_pw")
        if st.form_submit_button("Create account", type="primary"):
            client = ApiClient(API_URL)
            if call(lambda: client.register(email, password), "Registration failed"):
                st.session_state.token = client.login(email, password)
                st.session_state.email = email
                st.rerun()


# ---------------------------------------------------------------- sidebar


def render_sidebar(documents: list[dict]):
    pdf_names = [d["filename"] for d in documents]

    with st.sidebar:
        st.caption(f"Signed in as **{st.session_state.email}**")
        if st.button("Log out", width="stretch"):
            logout()
            st.rerun()

        if st.session_state.active_feature == CHAT:
            render_chat_sessions()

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
                with st.spinner(f"Processing {uploaded.name}..."):
                    result = call(lambda u=uploaded: api().upload(u.name, u.getvalue()), uploaded.name)
                if result:
                    st.success(
                        f"{result['filename']}: {result['total_pages']} pages, "
                        f"{result['total_chunks']} chunks"
                    )
            st.rerun()

        st.divider()
        st.subheader("📂 Uploaded Documents")
        if not documents:
            st.info("No PDF documents uploaded yet.")
        for document in documents:
            status = "" if document["indexed"] else " · ⚠️ not indexed"
            if document.get("ocr_pages"):
                status += f" · 🔍 OCR on {document['ocr_pages']} page(s)"
            st.write(document["filename"])
            st.caption(f"Size: {document['size_kb']} KB{status}")

        has_unindexed = any(not d["indexed"] for d in documents)
        if has_unindexed and st.button("Index missing PDFs", width="stretch"):
            with st.spinner("Indexing..."):
                call(lambda: api().reindex(), "Indexing failed")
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
            for filename in targets:
                call(lambda f=filename: api().delete(f), "PDF deletion failed")
            reset_results()
            st.rerun()


# ---------------------------------------------------------------- features


def render_feature_buttons():
    for column, (feature, icon) in zip(st.columns(len(FEATURES)), FEATURES.items(), strict=True):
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


def render_agent_steps(steps: list[str]):
    if steps:
        with st.expander("🧠 Agent steps"):
            for step in steps:
                st.markdown(f"- {step}")


def render_sources(sources: list[dict]):
    if sources:
        st.markdown("**Sources**")
        for source in sources:
            page = f" — Page {source['page']}" if source["page"] is not None else ""
            st.caption(f"{source['filename']}{page}")


def stream_reply(question: str, filename: str | None) -> dict | None:
    """Show agent steps live in a status box and the answer token by token."""
    events = api().chat_stream(question, filename, st.session_state.session_id)
    status = st.status("Agent is thinking...", expanded=True)
    final: dict = {}

    def tokens():
        for event in events:
            kind = event["type"]
            if kind == "session":
                st.session_state.session_id = event["session_id"]
            elif kind == "step":
                status.markdown(f"- {event['text']}")
            elif kind == "token":
                yield event["text"]
            elif kind == "done":
                final.update(event)
            elif kind == "error":
                raise ApiError(500, event["detail"])

    st.write_stream(tokens())
    status.update(label="🧠 Agent steps", state="complete", expanded=False)
    return final or None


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
                render_agent_steps(message.get("agent_steps", []))

    question = st.chat_input(
        "Ask a question about the selected PDF or all PDFs...", disabled=not pdf_names
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            result = call(lambda: stream_reply(question, selected_filename), "Could not generate an answer")
        if result:
            st.session_state.session_id = result["session_id"]
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "agent_steps": result["agent_steps"],
            })
            add_history("Asked a question in Chat with PDFs", question)
            st.rerun()

    if st.session_state.messages and st.button("New Chat"):
        start_new_chat()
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
            with st.spinner("Comparing PDFs..."):
                result = call(lambda: api().compare(pdf_1, pdf_2), "PDF comparison failed")
            if result:
                st.session_state.comparison = result
                add_history("Compared PDFs", [pdf_1, pdf_2])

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
        with st.spinner("Generating PDF summaries..."):
            summaries = call(lambda: api().summarize(filenames), "Summary generation failed")
        if summaries:
            st.session_state.summaries = summaries
            add_history("Summarized PDFs", filenames)

    if st.session_state.summaries:
        for filename, summary in st.session_state.summaries.items():
            st.subheader(f"📑 {filename}")
            st.markdown(summary)
            st.divider()
        if st.button("Clear Summary"):
            st.session_state.summaries = {}
            st.rerun()


def render_usage():
    st.header("📊 Usage & Cost")
    days = st.selectbox("Period", [7, 30, 90], index=1, format_func=lambda d: f"Last {d} days")
    report = call(lambda: api().usage(days), "Could not load usage")
    if not report:
        return

    total, tokens, calls, latency = st.columns(4)
    total.metric("Your cost", f"${report['total_cost_usd']:.4f}")
    tokens.metric("Tokens (in / out)", f"{report['input_tokens']:,} / {report['output_tokens']:,}")
    calls.metric("OpenAI calls", report["calls"])
    latency.metric(
        "Avg LLM latency",
        f"{report['avg_llm_latency_ms'] / 1000:.1f}s" if report["avg_llm_latency_ms"] else "–",
    )

    budget = report["budget_usd"]
    spent = report["spent_this_month_usd"]
    if budget:
        st.progress(min(spent / budget, 1.0), text=f"Monthly budget (all users): ${spent:.4f} of ${budget:.2f}")
    else:
        st.caption(f"Spent this month (all users): ${spent:.4f}. Set BUDGET_USD to enforce a limit.")

    if report["by_day"]:
        st.subheader("Cost per day")
        st.bar_chart(
            {"date": [d["date"] for d in report["by_day"]], "cost (USD)": [d["cost_usd"] for d in report["by_day"]]},
            x="date", y="cost (USD)",
        )
    if report["by_operation"]:
        st.subheader("By feature")
        st.dataframe(
            [
                {
                    "Feature": row["operation"],
                    "Calls": row["calls"],
                    "Input tokens": row["input_tokens"],
                    "Output tokens": row["output_tokens"],
                    "Cost (USD)": round(row["cost_usd"], 5),
                }
                for row in report["by_operation"]
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No OpenAI usage recorded in this period yet.")


def main():
    st.set_page_config(page_title="Multi-PDF RAG Chatbot", page_icon="📚", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    if not st.session_state.token:
        render_login()
        return

    st.title("📚 Multi-PDF RAG Chatbot")
    st.caption("Chat with, summarize and compare your PDFs")
    st.divider()

    documents = call(lambda: api().list_documents(), "Could not load PDFs") or []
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
    elif feature == USAGE:
        render_usage()
    else:
        st.info("Choose a feature above to get started.")


main()
