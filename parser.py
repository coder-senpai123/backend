"""
parser.py
---------
PDF extraction using PyMuPDF (fitz).
Extracts:
  - Full text per page
  - Word-level bounding boxes via page.get_text("words")
  - Page dimensions (width, height) for bbox normalization
"""

import fitz  # PyMuPDF


def extract_pdf(pdf_path: str) -> dict:
    """
    Open a PDF and extract text + word bboxes for each page.

    Returns:
        {
            page_idx (0-based int): {
                "text":   str,
                "words":  list of [x0, y0, x1, y1, word, block_no, line_no, word_no],
                "width":  float,   # page width in pts
                "height": float,   # page height in pts
            },
            ...
        }
    """
    result = {}

    doc = fitz.open(pdf_path)
    for page_idx, page in enumerate(doc):
        rect = page.rect
        width = rect.width
        height = rect.height

        # Full text (used for LLM prompt)
        text = page.get_text("text") or ""

        # Word-level data: each item is (x0, y0, x1, y1, word, block_no, line_no, word_no)
        raw_words = page.get_text("words")
        words = [
            {
                "x0": w[0],
                "y0": w[1],
                "x1": w[2],
                "y1": w[3],
                "text": w[4],
                "block_no": w[5],
                "line_no": w[6],
                "word_no": w[7],
            }
            for w in raw_words
        ]

        result[page_idx] = {
            "text": text,
            "words": words,
            "width": width,
            "height": height,
        }

    doc.close()
    return result


def build_combined_text(pages: dict) -> str:
    """Concatenate text from all pages with page separator markers."""
    parts = []
    for page_idx in sorted(pages.keys()):
        parts.append(f"--- PAGE {page_idx + 1} ---\n{pages[page_idx]['text']}")
    return "\n\n".join(parts)
