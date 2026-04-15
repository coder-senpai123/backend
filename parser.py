"""
parser.py
---------
PDF extraction using PyMuPDF (fitz).
Extracts:
  - Full text per page
  - Word-level bounding boxes via page.get_text("words")
  - Page dimensions (width, height) for bbox normalization

Improvements:
  - Filters out empty / whitespace-only word tokens that PyMuPDF sometimes emits
  - Strips invisible / zero-area word boxes that corrupt span building
"""

import fitz  # PyMuPDF


def extract_pdf(pdf_path: str) -> dict:
    """
    Open a PDF and extract text + word bboxes for each page.

    Returns:
        {
            page_idx (0-based int): {
                "text":   str,
                "words":  list of word dicts,
                "width":  float,   # page width in pts
                "height": float,   # page height in pts
            },
            ...
        }
    """
    result = {}

    doc = fitz.open(pdf_path)
    for page_idx, page in enumerate(doc):
        rect   = page.rect
        width  = rect.width
        height = rect.height

        # Full text (used for LLM prompt)
        text = page.get_text("text") or ""

        # Word-level data: each item is (x0, y0, x1, y1, word, block_no, line_no, word_no)
        raw_words = page.get_text("words")
        words = []
        for w in raw_words:
            word_text = w[4].strip()
            # Skip empty tokens and zero-area boxes
            if not word_text:
                continue
            x0, y0, x1, y1 = w[0], w[1], w[2], w[3]
            if x1 <= x0 or y1 <= y0:
                continue
            words.append(
                {
                    "x0":       x0,
                    "y0":       y0,
                    "x1":       x1,
                    "y1":       y1,
                    "text":     word_text,
                    "block_no": w[5],
                    "line_no":  w[6],
                    "word_no":  w[7],
                }
            )

        result[page_idx] = {
            "text":   text,
            "words":  words,
            "width":  width,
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
