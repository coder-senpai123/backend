"""
llm.py
------
Calls the Mistral API using the specific client.beta.conversations.start format.
Dynamically extracts all fields and line items from the provided text.
"""

import json
import os
import re

from mistralai.client import Mistral

API_KEY    = os.environ.get("MISTRAL_API_KEY", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "mistral-large-2512")


class LLMError(Exception):
    pass


_MAX_TEXT_CHARS = 6000


def _build_prompt(text: str) -> str:
    if len(text) > _MAX_TEXT_CHARS:
        text = text[:_MAX_TEXT_CHARS] + "\n[... text truncated ...]"
    return f"""You are a precise document parsing assistant. Extract structured fields from the bill/invoice text below.

CRITICAL RULES — follow exactly:
1. Return ONLY a raw JSON object. No explanation, no markdown fences, no extra text.
2. Preserve the EXACT strings as they appear in the document. Do not reformat currencies, numbers, or dates.
3. Extract all general metadata (vendor, customer, dates, totals, notes) as top-level keys.
4. VENDOR vs CUSTOMER: The Vendor is the business issuing the bill and getting paid. The Customer is the person/business being billed. Never swap them.

LINE ITEMS — CRITICAL:
5. If the document has line items / products, extract them into a JSON array called "items".
6. Each item object MUST use these exact field names (only include fields actually present):
   - "description"  → the item name or description text
   - "quantity"     → the qty/units column value
   - "unit_price"   → the PER-UNIT price (rate, unit price, MRP per unit — NOT the row total)
   - "line_total"   → the ROW total = quantity × unit_price (the rightmost amount column for that row)
   - "hsn"          → HSN/SAC code if present
   - "discount"     → discount amount/percentage if present
   IMPORTANT: "unit_price" and "line_total" are DIFFERENT columns. unit_price is per unit. line_total is the row amount.
   If quantity=1, unit_price and line_total may be the same number — still emit BOTH fields with the correct values.

TOTALS — at invoice level (outside "items"):
7. Use "subtotal" for the pre-tax total, "tax" for the tax amount/percentage, "total_amount" for the final payable amount.
   These are DIFFERENT from any per-row "line_total" inside items.

Example output structure (adapt to the actual document — omit fields not present):
{{
  "vendor_name": "...",
  "vendor_address": "...",
  "customer_name": "...",
  "customer_address": "...",
  "invoice_number": "...",
  "date": "...",
  "due_date": "...",
  "items": [
    {{
      "description": "...",
      "quantity": "2",
      "unit_price": "500",
      "line_total": "1000"
    }},
    {{
      "description": "...",
      "quantity": "1",
      "unit_price": "250",
      "line_total": "250"
    }}
  ],
  "subtotal": "1250",
  "tax": "225",
  "total_amount": "1475"
}}

Bill text:
-----------
{text}
-----------
"""


def _clean_response(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def call_gemini(text: str) -> dict:
    if not API_KEY:
        raise LLMError(
            "MISTRAL_API_KEY is not set. Please specify it in your .env file "
            "or Render Dashboard environment variables."
        )

    client = Mistral(api_key=API_KEY)
    prompt = _build_prompt(text)

    inputs = [{"role": "user", "content": prompt}]

    completion_args = {
        "temperature": 0.0,
        "max_tokens": 4096,
        "top_p": 1,
    }

    try:
        response = client.beta.conversations.start(
            inputs=inputs,
            model=MODEL_NAME,
            instructions="",
            completion_args=completion_args,
            tools=[],
        )
        print("Raw API response:", response)

        raw = ""
        if hasattr(response, "outputs") and len(response.outputs) > 0:
            raw = response.outputs[0].content
        elif hasattr(response, "choices") and len(response.choices) > 0:
            raw = response.choices[0].message.content
        elif hasattr(response, "message") and hasattr(response.message, "content"):
            raw = response.message.content
        elif isinstance(response, dict):
            if "outputs" in response and len(response["outputs"]) > 0:
                raw = response["outputs"][0]["content"]
            elif "choices" in response:
                raw = response["choices"][0]["message"]["content"]
        else:
            raw = str(response)

    except Exception as e:
        raise LLMError(f"Mistral API request failed: {e}")

    if not raw:
        raise LLMError("Mistral API returned an empty response.")

    cleaned = _clean_response(raw)

    # Unwrap single-element array if model wrapped the object
    if cleaned.startswith("[") and cleaned.endswith("]"):
        try:
            arr = json.loads(cleaned)
            if len(arr) > 0:
                cleaned = json.dumps(arr[0])
        except Exception:
            pass

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        match = re.search(r'(\{.*\})', cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
            except Exception:
                raise LLMError(
                    f"Failed to parse model response as JSON. Error: {e}. Raw: {cleaned[:400]}"
                )
        else:
            raise LLMError(
                f"Failed to parse model response as JSON. Error: {e}. Raw: {cleaned[:400]}"
            )

    print("[llm] Successfully extracted dynamic schema with Mistral API")
    return data
