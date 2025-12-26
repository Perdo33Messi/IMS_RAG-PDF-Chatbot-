import os
import subprocess
import tempfile
from typing import List

from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

EMBED_MODEL = "text-embedding-3-large"
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def _extract_text_chunks_with_llama_reader(path: str) -> List[str]:
    reader = PDFReader()
    docs = reader.load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks: List[str] = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return [c.strip() for c in chunks if isinstance(c, str) and c.strip()]


def _run_ocrmypdf(in_path: str, out_path: str, lang: str = "eng") -> None:
    # --skip-text: 如果 PDF 已有文本层就跳过 OCR
    cmd = ["ocrmypdf", "-l", lang, "--skip-text", in_path, out_path]
    subprocess.run(cmd, check=True)


def load_and_chunk_pdf(path: str, ocr_lang: str = "eng") -> List[str]:
    if not path or not isinstance(path, str):
        raise ValueError("load_and_chunk_pdf: path must be a non-empty string")
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF file not found: {path}")

    # 1) first try direct extraction
    chunks = _extract_text_chunks_with_llama_reader(path)
    if chunks:
        return chunks

    # 2) fallback to OCR (requires ocrmypdf + tesseract installed)
    with tempfile.TemporaryDirectory() as td:
        ocr_pdf = os.path.join(td, "ocr.pdf")
        try:
            _run_ocrmypdf(path, ocr_pdf, lang=ocr_lang)
        except FileNotFoundError as e:
            raise ValueError(
                "No text extracted and ocrmypdf not found. "
                "Install it: sudo apt-get install -y ocrmypdf tesseract-ocr"
            ) from e

        chunks = _extract_text_chunks_with_llama_reader(ocr_pdf)
        if chunks:
            return chunks

    raise ValueError(
        "load_and_chunk_pdf: extracted 0 text chunks. "
        "This PDF likely has no extractable text, even after OCR."
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    cleaned: List[str] = []
    for t in texts:
        if t is None:
            continue
        if not isinstance(t, str):
            t = str(t)
        t = t.strip()
        if t:
            cleaned.append(t)

    if not cleaned:
        raise ValueError("embed_texts: no valid texts")

    MAX_CHARS = 12000
    cleaned = [t if len(t) <= MAX_CHARS else t[:MAX_CHARS] for t in cleaned]

    BATCH_SIZE = 128
    all_vecs: List[List[float]] = []
    for i in range(0, len(cleaned), BATCH_SIZE):
        batch = cleaned[i : i + BATCH_SIZE]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        all_vecs.extend([item.embedding for item in resp.data])
    return all_vecs
