from pathlib import Path
import time
import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG PDF Assistant", page_icon="📄", layout="centered")


# =============================================================================
# Config
# =============================================================================

def _backend_base() -> str:
    # Your FastAPI server
    return os.getenv("BACKEND_BASE", "http://127.0.0.1:8000")

def _inngest_api_base() -> str:
    # Inngest dev server API used for polling run output
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


# =============================================================================
# File handling
# =============================================================================

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_path.write_bytes(file.getbuffer())
    return file_path


# =============================================================================
# Emit events via FastAPI (not via Inngest /e)
# =============================================================================

def emit_ingest(pdf_path: str, source_id: str) -> str | None:
    url = f"{_backend_base()}/emit/ingest"
    resp = requests.post(
        url,
        json={"pdf_path": pdf_path, "source_id": source_id},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("event_id")

def emit_query(question: str, top_k: int) -> str | None:
    url = f"{_backend_base()}/emit/query"
    resp = requests.post(
        url,
        json={"question": question, "top_k": top_k},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("event_id")


# =============================================================================
# Poll run output from Inngest dev server
# =============================================================================

def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])

def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    last_status = None

    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status

            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}

            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}: {run.get('error') or ''}")

        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")

        time.sleep(poll_interval_s)


# =============================================================================
# UI
# =============================================================================

st.title("📄 RAG PDF Assistant")

with st.expander("Debug: endpoints", expanded=False):
    st.write("FastAPI backend:", _backend_base())
    st.write("Inngest API base (polling):", _inngest_api_base())

# ----------------------------
# Ingest section
# ----------------------------
st.header("Upload a PDF to ingest")

uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    with st.spinner("Uploading and triggering ingestion..."):
        path = save_uploaded_pdf(uploaded)

        try:
            _ = emit_ingest(str(path.resolve()), path.name)
        except Exception as e:
            st.error(f"Failed to emit ingest event: {e}")
            st.stop()

        time.sleep(0.3)

    st.success(f"Triggered ingestion for: {path.name}")
    st.caption("You can upload another PDF if you like.")

st.divider()

# ----------------------------
# Query section
# ----------------------------
st.header("Ask a question about your PDFs")

with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Sending query event and waiting for output..."):
        try:
            event_id = emit_query(question.strip(), int(top_k))
        except Exception as e:
            st.error(f"Failed to emit query event: {e}")
            st.stop()

        if not event_id:
            st.error("Backend emitted query event, but no event_id was returned.")
            st.stop()

        try:
            output = wait_for_run_output(event_id)
        except Exception as e:
            st.error(f"Failed while waiting for run output: {e}")
            st.stop()

    answer = output.get("answer", "")
    sources = output.get("sources", [])

    st.subheader("Answer")
    st.write(answer or "(No answer returned)")

    if sources:
        st.caption("Sources")
        for s in sources:
            st.write(f"- {s}")
