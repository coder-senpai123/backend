"""
mapper.py
---------
Maps dynamic LLM-extracted field values (objects, arrays, primitives) back to
bounding boxes in the PDF.

KEY IMPROVEMENTS over v1:
- Row-aware line item matching: once any field in a line item is located, all
  subsequent fields in that same item get a strong score bonus if they are on
  the same horizontal band (same table row), preventing unit_price/line_total
  cross-column confusion.
- Richer FIELD_ANCHORS covering line_total, hsn, discount, and common Indian
  invoice terminology.
- Description-first ordering inside list items so the most-unique field anchors
  the row before numeric columns are matched.
- Tighter tie-breaking: same-row candidates are always preferred over
  same-score candidates on different rows.

COORDINATE SYSTEM:
- PyMuPDF top-left origin, y increases downward — same as react-pdf CSS.
- Normalized to 0–100 pct of page dimensions.
"""

import re

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MATCH_THRESHOLD      = 0.72   # Minimum gate score to be a candidate
DEFAULT_MAX_SPAN_WORDS = 8
MAX_SPAN_WORDS_CAP   = 30

# How many PDF points tolerance counts as "same horizontal row"
ROW_Y_TOLERANCE_PT   = 10.0
# Score bonus applied to candidates that sit in the same row as the anchor field
ROW_SCORE_BONUS      = 0.20

# Fields to try first when building row hints for a line item.
# More unique / longer text fields are better anchors.
_DESCRIPTION_PRIORITY = {
    "description", "name", "item", "product", "service",
    "particulars", "details", "narration",
}

FIELD_ANCHORS: dict[str, list[str]] = {
    # ── Invoice-level metadata ──────────────────────────────────────────────
    "bill_number":       ["invoice no", "invoice", "bill no", "ref", "reference", "inv", "order no"],
    "invoice_number":    ["invoice no", "invoice", "bill no", "ref", "inv"],
    "date":              ["date", "issued", "bill date", "invoice date", "invoice dt"],
    "due_date":          ["due", "payment due", "due date", "pay by"],
    # ── Vendor ──────────────────────────────────────────────────────────────
    "vendor_name":       ["from", "supplier", "vendor", "company", "seller", "billed by", "sold by"],
    "vendor_address":    ["address", "from", "location", "supplier address"],
    "vendor_gstin":      ["gstin", "gst no", "gst number", "gstin/uin"],
    "vendor_pan":        ["pan", "pan no"],
    # ── Customer ────────────────────────────────────────────────────────────
    "customer_name":     ["to", "bill to", "customer", "client", "buyer", "sold to", "ship to", "consignee"],
    "customer_address":  ["address", "bill to", "ship to", "delivery", "customer address"],
    "customer_gstin":    ["gstin", "buyer gstin", "customer gst"],
    # ── Invoice-level totals ─────────────────────────────────────────────────
    "subtotal":          ["subtotal", "sub total", "sub-total", "net amount", "taxable amount", "taxable value"],
    "tax":               ["tax", "gst", "vat", "cgst", "sgst", "igst", "tax amount", "total tax"],
    "total_amount":      ["total", "grand total", "net payable", "amount payable", "payable",
                          "balance due", "total amount", "invoice total", "total due"],
    "discount":          ["discount", "disc", "rebate", "less discount"],
    "payment_method":    ["payment", "mode", "method", "paid by", "payment mode"],
    "notes":             ["note", "notes", "terms", "remarks", "memo", "narration"],
    # ── Line-item column fields ──────────────────────────────────────────────
    "description":       ["description", "item", "product", "service", "particulars",
                          "details", "narration", "goods/service"],
    "quantity":          ["qty", "quantity", "units", "nos", "pcs", "no of units"],
    "unit_price":        ["unit price", "unit rate", "rate", "price", "per unit",
                          "mrp", "basic price", "price/unit"],
    "line_total":        ["amount", "total", "line total", "net", "value", "row total",
                          "taxable value", "item total", "gross amount"],
    "hsn":               ["hsn", "sac", "hsn/sac", "code", "hsn code"],
    "item_discount":     ["discount", "disc", "rebate"],
    "item_tax":          ["tax", "gst", "igst", "cgst", "sgst", "item tax"],
}

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_CURRENCY_RE = re.compile(r"[₹$€£¥]|rs\.?\s*|inr\s*", re.IGNORECASE)
_NOISE_RE    = re.compile(r"[,\s]+")


def _normalize(s: str) -> str:
    s = _CURRENCY_RE.sub("", s)
    s = _NOISE_RE.sub(" ", s)
    return s.lower().strip()


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

try:
    from rapidfuzz import fuzz as _rfuzz

    def _ratio(a: str, b: str) -> float:
        return _rfuzz.ratio(a, b) / 100.0

    def _partial_ratio(a: str, b: str) -> float:
        return _rfuzz.partial_ratio(a, b) / 100.0

    def _token_set_ratio(a: str, b: str) -> float:
        return _rfuzz.token_set_ratio(a, b) / 100.0

except ImportError:
    import difflib

    def _ratio(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, a, b).ratio()

    def _partial_ratio(a: str, b: str) -> float:
        if a in b or b in a:
            return 1.0
        return difflib.SequenceMatcher(None, a, b).ratio()

    def _token_set_ratio(a: str, b: str) -> float:
        return _ratio(a, b)


def _gate_score(norm_value: str, norm_span: str) -> float:
    return _partial_ratio(norm_value, norm_span)


def _rank_score(norm_value: str, norm_span: str) -> float:
    r   = _ratio(norm_value, norm_span)
    tsr = _token_set_ratio(norm_value, norm_span)
    return max(r, tsr * 0.9)


# ---------------------------------------------------------------------------
# BBox normalization
# ---------------------------------------------------------------------------

_PADDING_PCT = 0.4


def _normalize_bbox(
    x0: float, y0: float, x1: float, y1: float,
    page_width: float, page_height: float,
) -> list[float]:
    px = _PADDING_PCT
    py = _PADDING_PCT * (page_width / page_height)

    x0_pct = max(0.0, (x0 / page_width)  * 100 - px)
    y0_pct = max(0.0, (y0 / page_height) * 100 - py)
    x1_pct = min(100.0, (x1 / page_width)  * 100 + px)
    y1_pct = min(100.0, (y1 / page_height) * 100 + py)

    return [round(x0_pct, 4), round(y0_pct, 4), round(x1_pct, 4), round(y1_pct, 4)]


# ---------------------------------------------------------------------------
# Span building
# ---------------------------------------------------------------------------

def _build_spans(words: list[dict], max_span_words: int = DEFAULT_MAX_SPAN_WORDS) -> list[dict]:
    """Consecutive same-block word spans of length 1–max_span_words."""
    sorted_words = sorted(
        words, key=lambda w: (w["block_no"], w["line_no"], w["word_no"])
    )
    spans = []
    n = len(sorted_words)

    for start in range(n):
        text = ""
        sx0, sy0 = sorted_words[start]["x0"], sorted_words[start]["y0"]
        sx1, sy1 = sorted_words[start]["x1"], sorted_words[start]["y1"]

        for end in range(start, min(start + max_span_words, n)):
            w = sorted_words[end]
            if end > start and w["block_no"] != sorted_words[start]["block_no"]:
                break
            text  = (text + " " + w["text"]).strip()
            sx0   = min(sx0, w["x0"])
            sy0   = min(sy0, w["y0"])
            sx1   = max(sx1, w["x1"])
            sy1   = max(sy1, w["y1"])
            spans.append({
                "text":      text,
                "x0": sx0,   "y0": sy0,
                "x1": sx1,   "y1": sy1,
                "block_no":  sorted_words[start]["block_no"],
                "line_no":   sorted_words[start]["line_no"],
                "word_count": end - start + 1,
            })
    return spans


def _span_id(page_idx: int, span: dict) -> str:
    return f"{page_idx}_{span['block_no']}_{span['line_no']}_{span['x0']:.2f}_{span['x1']:.2f}"


# ---------------------------------------------------------------------------
# Anchor-based tie-breaking
# ---------------------------------------------------------------------------

def _anchor_distance(span: dict, anchor_spans: list[dict]) -> float:
    if not anchor_spans:
        return float("inf")
    return min(
        abs(span["line_no"] - a["line_no"]) + abs(span["block_no"] - a["block_no"])
        for a in anchor_spans
    )


def _find_anchor_spans(all_spans: list[dict], field_name: str) -> list[dict]:
    anchors = FIELD_ANCHORS.get(field_name, [])
    matched = []
    for span in all_spans:
        norm = _normalize(span["text"])
        for anchor in anchors:
            if anchor in norm or _ratio(norm, anchor) > 0.85:
                matched.append(span)
                break
    return matched


# ---------------------------------------------------------------------------
# Core primitive mapper (internal)
# ---------------------------------------------------------------------------

def _map_primitive(
    value,
    pages: dict,
    field_context: str,
    used_spans: set,
    row_hint: dict | None = None,
) -> dict:
    """
    Map a single scalar value to a bbox.

    row_hint (optional): {"page_idx": int, "y_center_pt": float}
        When provided, candidates on the same page within ROW_Y_TOLERANCE_PT of
        y_center_pt receive a ROW_SCORE_BONUS, strongly preferring same-row cells.
    """
    if value is None or str(value).strip() in ("", "N/A", "null", "None"):
        return {"value": value, "bbox": None, "page": None, "confidence": 0.0}

    norm_value  = _normalize(str(value))
    value_words = len(norm_value.split())
    effective_max = min(max(DEFAULT_MAX_SPAN_WORDS, value_words + 2), MAX_SPAN_WORDS_CAP)

    page_spans = {
        idx: _build_spans(data["words"], effective_max)
        for idx, data in pages.items()
    }

    # ── Collect candidates ──────────────────────────────────────────────────
    candidates: list[tuple[float, float, dict, int]] = []

    for page_idx, spans in page_spans.items():
        for span in spans:
            sid = _span_id(page_idx, span)
            if sid in used_spans:
                continue

            norm_span = _normalize(span["text"])
            gate      = _gate_score(norm_value, norm_span)
            if gate < MATCH_THRESHOLD:
                continue

            rank = _rank_score(norm_value, norm_span)

            # ── Row-awareness bonus ─────────────────────────────────────────
            if row_hint and page_idx == row_hint["page_idx"]:
                span_y_center = (span["y0"] + span["y1"]) / 2
                if abs(span_y_center - row_hint["y_center_pt"]) <= ROW_Y_TOLERANCE_PT:
                    rank = min(1.0, rank + ROW_SCORE_BONUS)

            candidates.append((rank, gate, span, page_idx))

    if not candidates:
        return {"value": value, "bbox": None, "page": None, "confidence": 0.0}

    # ── Pick best candidate ─────────────────────────────────────────────────
    max_rank = max(c[0] for c in candidates)
    top = [c for c in candidates if c[0] >= max_rank - 0.05]

    if len(top) == 1:
        rank_score, _, best_span, best_page_idx = top[0]
        final_score = rank_score
    else:
        # Tie-break using header anchor proximity
        all_flat = []
        for p_idx, spans in page_spans.items():
            for s in spans:
                if _span_id(p_idx, s) not in used_spans:
                    all_flat.append(s)

        anchor_spans = _find_anchor_spans(all_flat, field_context)

        best_rank        = -1.0
        best_anchor_dist = float("inf")
        best_span        = None
        best_page_idx    = None
        final_score      = 0.0

        for rank_score, gate_score, span, page_idx in top:
            dist = _anchor_distance(span, anchor_spans)
            if dist < best_anchor_dist or (
                dist == best_anchor_dist and rank_score > best_rank
            ):
                best_anchor_dist = dist
                best_rank        = rank_score
                best_span        = span
                best_page_idx    = page_idx
                final_score      = rank_score

    # ── Compute final bbox ──────────────────────────────────────────────────
    page_data = pages[best_page_idx]
    bbox_pct  = _normalize_bbox(
        best_span["x0"], best_span["y0"],
        best_span["x1"], best_span["y1"],
        page_data["width"], page_data["height"],
    )

    # Mark this physical span as used
    used_spans.add(_span_id(best_page_idx, best_span))

    return {
        "value":      value,
        "bbox":       bbox_pct,
        "page":       best_page_idx + 1,
        "confidence": round(final_score, 4),
    }


# ---------------------------------------------------------------------------
# Row-aware line-item mapper
# ---------------------------------------------------------------------------

def _map_line_item(item: dict, pages: dict, used_spans: set) -> dict:
    """
    Map a single line-item dict with row-awareness.

    Strategy:
    1. Map "description" (or any high-priority text field) first — it is the
       most unique and anchors the horizontal row.
    2. For all subsequent fields, pass a row_hint derived from the anchor so
       numeric columns (quantity, unit_price, line_total) prefer candidates on
       the same row.
    """
    result: dict = {}
    row_hint: dict | None = None

    # Sort keys: description-like fields first, then others
    def _priority(k: str) -> int:
        return 0 if k.lower() in _DESCRIPTION_PRIORITY else 1

    sorted_keys = sorted(item.keys(), key=_priority)

    for k in sorted_keys:
        v = item[k]
        mapped = _map_primitive(v, pages, str(k), used_spans, row_hint)
        result[str(k)] = mapped

        # Build / refine row_hint from the first successfully located field
        if row_hint is None and isinstance(mapped, dict) and mapped.get("bbox") and mapped.get("page") is not None:
            page_idx   = mapped["page"] - 1          # convert to 0-based
            page_data  = pages[page_idx]
            y0_pt      = mapped["bbox"][1] * page_data["height"] / 100.0
            y1_pt      = mapped["bbox"][3] * page_data["height"] / 100.0
            row_hint   = {
                "page_idx":    page_idx,
                "y_center_pt": (y0_pt + y1_pt) / 2.0,
            }

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def map_fields(llm_input, pages: dict, field_context: str = "", used_spans: set = None) -> object:
    """
    Recursively maps an arbitrary LLM JSON output to PDF bounding boxes.

    - dicts   → recurse per key
    - lists   → each element mapped with row-awareness if element is a dict
    - scalars → _map_primitive
    """
    if used_spans is None:
        used_spans = set()

    if isinstance(llm_input, dict):
        return {
            str(k): map_fields(v, pages, str(k), used_spans)
            for k, v in llm_input.items()
        }

    if isinstance(llm_input, list):
        results = []
        for item in llm_input:
            if isinstance(item, dict):
                # Use row-aware mapper for table rows
                results.append(_map_line_item(item, pages, used_spans))
            else:
                results.append(map_fields(item, pages, field_context, used_spans))
        return results

    # Scalar primitive
    return _map_primitive(llm_input, pages, field_context, used_spans, row_hint=None)
