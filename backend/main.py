import os
import re
import json
import urllib.request
import urllib.error
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

app = FastAPI(title="TenaAssist Clinical Guideline RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
CHUNKS = []
EMBEDDINGS = None


def redact_pii(text: str) -> str:
    """Scrubs Ethiopian phone numbers, IDs, and patient names before inference."""
    text = re.sub(r"(\+251|0)[79]\d{8}", "[PHONE_REDACTED]", text)
    text = re.sub(r"\b\d{6,16}\b", "[ID_REDACTED]", text)
    text = re.sub(
        r"(?i)(patient|name|mr\.|mrs\.|ms\.)\s+[A-Z][a-z]+(\s+[A-Z][a-z]+)?",
        "[PATIENT_REDACTED]",
        text,
    )
    return text


def gemini_request(endpoint: str, payload: dict) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")
    url = f"https://googleapis.com{endpoint}?key={GEMINI_API_KEY}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8")
        raise RuntimeError(f"Gemini API error ({e.code}): {err_body}")


def get_embedding(text: str) -> np.ndarray:
    res = gemini_request(
        "models/text-embedding-004:embedContent",
        {"content": {"parts": [{"text": text}]}},
    )
    vec = np.array(res["embedding"]["values"], dtype=np.float32)
    return vec / max(np.linalg.norm(vec), 1e-10)


def load_and_index_pdf(pdf_path: str = "guideline.pdf"):
    global CHUNKS, EMBEDDINGS
    if not os.path.exists(pdf_path):
        print(f"Warning: {pdf_path} not found.")
        return

    reader = PdfReader(pdf_path)
    raw_chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i in range(0, len(text), 500):
            segment = text[i : i + 600].strip()
            if len(segment) > 60:
                raw_chunks.append({"page": page_num, "text": segment})

    CHUNKS = raw_chunks[:100]
    vectors = [get_embedding(c["text"]) for c in CHUNKS]
    EMBEDDINGS = np.vstack(vectors)
    print(f"Indexed {len(CHUNKS)} guideline segments from {pdf_path}.")


@app.on_event("startup")
def startup_event():
    try:
        load_and_index_pdf()
    except Exception as e:
        print(f"Startup indexing warning: {e}")


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health_check():
    return {"status": "ok", "indexed_chunks": len(CHUNKS)}


@app.post("/ask")
def ask_guideline(req: QueryRequest):
    if EMBEDDINGS is None or not CHUNKS:
        raise HTTPException(
            status_code=503,
            detail="Guideline index not ready. Check GEMINI_API_KEY and guideline.pdf.",
        )

    clean_question = redact_pii(req.question.strip())
    q_vec = get_embedding(clean_question)

    scores = np.dot(EMBEDDINGS, q_vec)
    top_indices = np.argsort(scores)[::-1][:3]
    retrieved = [CHUNKS[idx] for idx in top_indices]

    context_block = "\n\n".join(
        [f"[Page {item['page']}]: {item['text']}" for item in retrieved]
    )

    system_instruction = (
        "You are TenaAssist, a clinical decision-support assistant for Ethiopian Health Extension Workers (HEWs). "
        "Answer ONLY using the provided Ministry of Health IMNCI guideline excerpts. "
        "Highlight urgent danger signs and referral actions first using clear bullet points. "
        "Cite exact page numbers like [Page X]. If the answer is not in the excerpts, say: "
        "'This symptom is not covered in the loaded guideline—refer the patient to the nearest Health Center.'"
    )

    res = gemini_request(
        "models/gemini-2.5-flash:generateContent",
        {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [
                {
                    "parts": [
                        {
                            "text": f"Guideline Excerpts:\n{context_block}\n\nHEW Question: {clean_question}"
                        }
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1},
        },
    )

    answer_text = res["candidates"][0]["content"]["parts"][0]["text"]

    return {
        "sanitized_question": clean_question,
        "answer": answer_text,
        "citations": [
            {"page": c["page"], "snippet": c["text"][:180] + "..."} for c in retrieved
        ],
    }
