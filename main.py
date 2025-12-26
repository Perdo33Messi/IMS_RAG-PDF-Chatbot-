import logging
import os
import uuid

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

import inngest
import inngest.fast_api
from inngest.experimental import ai

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGUpsertResult, RAGSearchResult

load_dotenv()

# -----------------------------------------------------------------------------
# Inngest client
# -----------------------------------------------------------------------------
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

# -----------------------------------------------------------------------------
# Inngest Functions
# -----------------------------------------------------------------------------
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    """
    Event payload:
      {
        "pdf_path": "/absolute/path/to/file.pdf",
        "source_id": "optional-id"
      }
    """

    def _load(step_ctx=None) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    chunks_and_src = await ctx.step.run(
        "load-and-chunk",
        _load,
        output_type=RAGChunkAndSrc,
    )

    def _upsert(step_ctx=None) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id

        vecs = embed_texts(chunks)

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]

        QdrantStorage().upsert(ids, vecs, payloads)

        # NOTE: match your custom_types.py: field is "inngested"
        return RAGUpsertResult(inngested=len(chunks))

    upserted = await ctx.step.run(
        "embed-and-upsert",
        _upsert,
        output_type=RAGUpsertResult,
    )

    return upserted.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    """
    Event payload:
      {
        "question": "...",
        "top_k": 5
      }
    """

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    def _search(step_ctx=None) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    found = await ctx.step.run(
        "embed-and-search",
        _search,
        output_type=RAGSearchResult,
    )

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)

    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AI_PLATENCY_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY (or AI_PLATENCY_KEY) in environment/.env")

    adapter = ai.openai.Adapter(
        auth_key=api_key,
        model="gpt-4o-mini",
    )

    res = await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content},
            ],
        },
    )

    answer = res["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}


# -----------------------------------------------------------------------------
# FastAPI app + Inngest serve endpoint
# -----------------------------------------------------------------------------
app = FastAPI()
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])

# -----------------------------------------------------------------------------
# Extra endpoints for Streamlit to emit events (so Streamlit doesn't call /e)
# -----------------------------------------------------------------------------
class IngestReq(BaseModel):
    pdf_path: str
    source_id: str | None = None

class QueryReq(BaseModel):
    question: str
    top_k: int = 5

@app.post("/emit/ingest")
async def emit_ingest(req: IngestReq):
    ids = await inngest_client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={"pdf_path": req.pdf_path, "source_id": req.source_id or req.pdf_path},
        )
    )
    return {"event_id": ids[0] if ids else None}

@app.post("/emit/query")
async def emit_query(req: QueryReq):
    ids = await inngest_client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={"question": req.question, "top_k": req.top_k},
        )
    )
    return {"event_id": ids[0] if ids else None}
