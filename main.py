"""
main.py
-------
FastAPI application for the PDF Bill Parser backend.

Endpoint: POST /parse-bill
  - Accepts multipart/form-data with a 'file' field (PDF)
  - Returns structured JSON with extracted fields + bbox source mapping
"""

import os
import time
import tempfile

from dotenv import load_dotenv

# Load .env FIRST — before importing local modules that read env vars at module level
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from parser import extract_pdf, build_combined_text
from llm import call_gemini, LLMError
from mapper import map_fields


# ---------------------------------------------------------------------------
# Flatten helper
# ---------------------------------------------------------------------------

def _flatten_mapped_fields(obj, parent_key: str = "", sep: str = " ") -> dict:
    """
    Recursively flatten the nested mapper output into a 1-D dict for the
    frontend.

    Rules:
    - Leaf nodes (dicts with "value"/"bbox"/"page"/"confidence") are kept as-is.
    - Nested dicts are flattened with Title-cased key concatenation.
    - Lists become "ITEM 1 <field>", "ITEM 2 <field>", ... with the plural
      suffix stripped from the parent key (e.g. "ITEMS" → "ITEM").
    """
    items = []

    if isinstance(obj, dict):
        # Leaf node produced by mapper
        if "value" in obj and "bbox" in obj and "page" in obj:
            return {parent_key: obj} if parent_key else {}

        for k, v in obj.items():
            display_key = k.replace("_", " ").title()
            new_key = f"{parent_key}{sep}{display_key}" if parent_key else display_key
            items.extend(_flatten_mapped_fields(v, new_key, sep=sep).items())

    elif isinstance(obj, list):
        # Build singular prefix: "Items" → "Item", "Entries" → "Entry", etc.
        prefix = parent_key.upper() if parent_key else "ITEM"
        if prefix.endswith("IES"):
            prefix = prefix[:-3] + "Y"
        elif prefix.endswith("S") and not prefix.endswith("SS"):
            prefix = prefix[:-1]

        for i, v in enumerate(obj):
            new_key = f"{prefix} {i + 1}"
            items.extend(_flatten_mapped_fields(v, new_key, sep=sep).items())

    return dict(items)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PDF Bill Parser API",
    description="Extracts structured fields from bill PDFs and maps them to bbox coordinates.",
    version="1.1.0",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Main endpoint ─────────────────────────────────────────────────────────────
@app.post("/parse-bill")
async def parse_bill(file: UploadFile = File(...)):
    """
    Parse a PDF bill and return extracted fields with bounding box source mapping.

    - bbox values are percentages (0–100) of page dimensions.
    - Y-axis follows PyMuPDF convention (top-left origin, y increases downward),
      which matches react-pdf CSS layout.
    - confidence reflects fuzzy match score (0.0–1.0), not model probability.
    """
    # Validate file type
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    start_time = time.time()
    tmp_path   = None

    try:
        # ── Write to tempfile (safe for concurrent requests) ──────────────
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name
            content  = await file.read()
            tmp.write(content)

        # ── 1. Extract PDF text + word bboxes ─────────────────────────────
        try:
            pages = extract_pdf(tmp_path)
        except Exception as e:
            return JSONResponse(
                status_code=422,
                content={"status": "error", "error": f"PDF extraction failed: {e}"},
            )

        if not pages:
            return JSONResponse(
                status_code=422,
                content={"status": "error", "error": "No pages found in PDF."},
            )

        num_pages = len(pages)

        # ── 2. Build combined text for LLM ────────────────────────────────
        combined_text = build_combined_text(pages)

        if not combined_text.strip():
            return JSONResponse(
                status_code=422,
                content={
                    "status": "error",
                    "error": "No text could be extracted. The PDF may be scanned/image-based.",
                },
            )

        # ── 3. LLM extraction ─────────────────────────────────────────────
        try:
            llm_fields = call_gemini(combined_text)
        except LLMError as e:
            return JSONResponse(
                status_code=503,
                content={"status": "error", "error": str(e)},
            )

        # ── 4. Source mapping (bbox lookup) ───────────────────────────────
        mapped_fields     = map_fields(llm_fields, pages)
        flat_mapped_fields = _flatten_mapped_fields(mapped_fields)

        processing_time = round(time.time() - start_time, 2)

        return {
            "status": "success",
            "fields": flat_mapped_fields,
            "metadata": {
                "pages":           num_pages,
                "processing_time": f"{processing_time}s",
                "filename":        file.filename,
            },
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
