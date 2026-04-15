"""
mapper.py
---------
Maps LLM-extracted field values back to bounding boxes in the PDF.

COORDINATE SYSTEM:
- PyMuPDF top-left origin, y increases downward — same as react-pdf CSS.
- No Y-flip needed. Normalize to 0–100 pct of page dimensions.

PRECISION STRATEGY:
- Candidate gate:  span is a candidate if partial_ratio(value, span) >= threshold
  (catches cases where value is a substring of a longer span).
- Candidate rank:  sort by ratio(value, span) — this naturally prefers spans
  whose total text is CLOSEST in length to the value, avoiding overly wide boxes.
- Tie-break:       anchor-keyword proximity for duplicate values.
- Padding:         small pixel-equivalent padding added to bbox for visual clarity.
"""

import re

MATCH_THRESHOLD = 0.72
DEFAULT_MAX_SPAN_WORDS = 8   # raised dynamically for long values
MAX_SPAN_WORDS_CAP = 30     # hard cap to avoid O(n²) explosion

FIELD_ANCHORS: dict[str, list[str]] = {
    "bill_number":    ["invoice", "bill no", "ref", "reference", "number", "inv"],
    "date":           ["date", "issued", "bill date", "invoice date"],
    "due_date":       ["due", "payment due", "due date"],
    "vendor_name":    ["from", "supplier", "vendor", "company"],
    "vendor_address": ["address", "from", "location"],
    "customer_name":  ["to", "bill to", "customer", "client"],
    "subtotal":       ["subtotal", "sub total", "sub-total"],
    "tax":            ["tax", "gst", "vat", "cgst", "sgst", "igst"],
    "total_amount":   ["total", "grand total", "net payable", "amount payable", "payable"],
    "payment_method": ["payment", "mode", "method", "paid by"],
    "notes":          ["note", "notes", "terms", "remarks"],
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

    def _ratio(a: str, b: str) -> float:                  # type: ignore[misc]
        return difflib.SequenceMatcher(None, a, b).ratio()

    def _partial_ratio(a: str, b: str) -> float:          # type: ignore[misc]
        if a in b or b in a:
            return 1.0
        return difflib.SequenceMatcher(None, a, b).ratio()

    def _token_set_ratio(a: str, b: str) -> float:        # type: ignore[misc]
        return _ratio(a, b)


def _gate_score(norm_value: str, norm_span: str) -> float:
    """
    Score used to ADMIT a span as a candidate.
    Uses partial_ratio so that longer spans containing the value still qualify.
    """
    return _partial_ratio(norm_value, norm_span)


def _rank_score(norm_value: str, norm_span: str) -> float:
    """
    Score used to RANK candidates.
    Uses plain ratio, which penalises spans that are much longer or shorter
    than the value — ensuring the tightest-fitting bbox wins.
    Blend with token_set_ratio for multi-token values.
    """
    r   = _ratio(norm_value, norm_span)
    tsr = _token_set_ratio(norm_value, norm_span)
    return max(r, tsr * 0.9)   # slight discount on token_set to prefer tight spans


# ---------------------------------------------------------------------------
# BBox normalization  (no Y-flip; both PyMuPDF and react-pdf use top-left)
# ---------------------------------------------------------------------------

_PADDING_PCT = 0.4   # % of page dimension added as padding on each side


def _normalize_bbox(
    x0: float, y0: float, x1: float, y1: float,
    page_width: float, page_height: float,
) -> list[float]:
    px = _PADDING_PCT
    py = _PADDING_PCT * (page_width / page_height)  # scale padding to aspect ratio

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
                "text":     text,
                "x0": sx0, "y0": sy0,
                "x1": sx1, "y1": sy1,
                "block_no": sorted_words[start]["block_no"],
                "line_no":  sorted_words[start]["line_no"],
                "word_count": end - start + 1,
            })
    return spans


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
# Public API
# ---------------------------------------------------------------------------

def map_fields(llm_fields: dict, pages: dict) -> dict:
    """
    Map each LLM field value to a bbox in the source PDF.

    Returns:
        {field: {value, bbox: [x0%, y0%, x1%, y1%] | null, page, confidence}}
    """
    page_spans = {idx: _build_spans(data["words"]) for idx, data in pages.items()}

    result = {}

    for field_name, value in llm_fields.items():
        if not value:
            result[field_name] = {"value": value, "bbox": None, "page": None, "confidence": 0.0}
            continue

        norm_value  = _normalize(str(value))
        value_words = len(norm_value.split())

        # Scale span size to value length so long strings get full coverage
        effective_max = min(max(DEFAULT_MAX_SPAN_WORDS, value_words + 2), MAX_SPAN_WORDS_CAP)

        # Rebuild spans with effective max for this value
        page_spans = {
            idx: _build_spans(data["words"], effective_max)
            for idx, data in pages.items()
        }

        # ── Gate: collect candidates with partial_ratio ──────────────────────
        candidates: list[tuple[float, float, dict, int]] = []
        # tuple: (rank_score, gate_score, span, page_idx)

        for page_idx, spans in page_spans.items():
            for span in spans:
                norm_span  = _normalize(span["text"])
                gate       = _gate_score(norm_value, norm_span)
                if gate >= MATCH_THRESHOLD:
                    rank = _rank_score(norm_value, norm_span)
                    candidates.append((rank, gate, span, page_idx))

        if not candidates:
            result[field_name] = {"value": value, "bbox": None, "page": None, "confidence": 0.0}
            continue

        # ── Rank by rank_score (tighter spans win) ───────────────────────────
        max_rank = max(c[0] for c in candidates)
        top = [c for c in candidates if c[0] >= max_rank - 0.05]

        if len(top) == 1:
            rank_score, _, best_span, best_page_idx = top[0]
            final_score = rank_score
        else:
            # Tie-break by anchor proximity
            all_flat    = [s for spans in page_spans.values() for s in spans]
            anchor_spans = _find_anchor_spans(all_flat, field_name)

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

        page_data = pages[best_page_idx]
        bbox_pct  = _normalize_bbox(
            best_span["x0"], best_span["y0"],
            best_span["x1"], best_span["y1"],
            page_data["width"], page_data["height"],
        )

        result[field_name] = {
            "value":      value,
            "bbox":       bbox_pct,
            "page":       best_page_idx + 1,
            "confidence": round(final_score, 4),
        }

    return result
