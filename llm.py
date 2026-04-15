"""
llm.py
------
Calls the Mistral API using the specific client.beta.conversations.start format.
"""

import json
import os
import re

from mistralai.client import Mistral

API_KEY    = os.environ.get("MISTRAL_API_KEY", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "mistral-large-2512")


class LLMError(Exception):
    pass


TARGET_FIELDS = [
    "bill_number",
    "date",
    "due_date",
    "vendor_name",
    "vendor_address",
    "customer_name",
    "subtotal",
    "tax",
    "total_amount",
    "payment_method",
    "notes",
]

_FIELD_DESCRIPTIONS = """
- bill_number:    Invoice or bill number / reference ID
- date:           Bill issue date
- due_date:       Payment due date
- vendor_name:    Name of the business/company issuing the invoice (usually at the very top header, receiving the payment)
- vendor_address: Full address of the vendor
- customer_name:  Name of the client / customer / "Bill To" / "Invoice To" recipient who is paying the bill
- subtotal:       Amount before tax (exact string from document)
- tax:            Tax amount (exact string from document, e.g. GST, VAT)
- total_amount:   Final total / grand total / net payable (exact string)
- payment_method: Payment mode if mentioned
- notes:          Any footer notes, payment terms, or remarks
"""

_MAX_TEXT_CHARS = 6000


def _build_prompt(text: str) -> str:
    if len(text) > _MAX_TEXT_CHARS:
        text = text[:_MAX_TEXT_CHARS] + "\n[... text truncated ...]"
    return f"""You are a precise document parsing assistant. Extract structured fields from the bill/invoice text below.

CRITICAL RULES — follow exactly:
1. Return ONLY a raw JSON object. No markdown fences, no explanation, no extra text.
2. Preserve the EXACT strings as they appear in the document (do not reformat dates, currency, etc.).
   This is essential — the values will be used to locate text positions in the original PDF.
3. If a field is not present, set its value to null.
4. Do NOT include line items or tables — scalar fields only.
5. VENDOR vs CUSTOMER: The Vendor is the business issuing the bill and getting paid (typically in the main header). The Customer is the person or business being billed (typically under labels like "Bill To", "Invoice To", "Customer"). Never swap them.

Fields to extract:
{_FIELD_DESCRIPTIONS}

JSON schema (return exactly this structure):
{{
  "bill_number": "...",
  "date": "...",
  "due_date": "...",
  "vendor_name": "...",
  "vendor_address": "...",
  "customer_name": "...",
  "subtotal": "...",
  "tax": "...",
  "total_amount": "...",
  "payment_method": "...",
  "notes": "..."
}}

Bill text:
-----------
{text}
-----------
"""


def _clean_response(raw: str) -> str:
    raw = raw.strip()
    # Strip markdown code fences if the model wraps the JSON
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def call_gemini(text: str) -> dict:
    """
    Extract bill fields using the requested Mistral mistralai.client beta API structure.
    Function name kept as `call_gemini` to avoid changing main.py.
    """
    if not API_KEY:
        raise LLMError("MISTRAL_API_KEY is not set. Please specify it in your .env file or Render Dashboard environment variables.")

    client = Mistral(api_key=API_KEY)
    
    prompt = _build_prompt(text)

    # Replicating the exact structure requested
    inputs = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    completion_args = {
        "temperature": 0.0,  # Highly recommended to be 0 for parsing/data extraction JSON
        "max_tokens": 2048,
        "top_p": 1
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
        
        # Depending on SDK version, we safely extract the string content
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
            # Fallback
            raw = str(response)

    except Exception as e:
        raise LLMError(f"Mistral API request failed: {e}")

    if not raw:
        raise LLMError("Mistral API returned an empty response.")

    cleaned = _clean_response(raw)
    
    # Try parsing the JSON
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        # One last ditch effort to regex out just the { ... } block
        match = re.search(r'(\{.*\})', cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
            except:
                raise LLMError(f"Failed to parse model response as JSON. Error: {e}. Raw: {cleaned[:400]}")
        else:
            raise LLMError(f"Failed to parse model response as JSON. Error: {e}. Raw: {cleaned[:400]}")

    for field in TARGET_FIELDS:
        if field not in data:
            data[field] = None

    print(f"[llm] Successfully extracted with Mistral API ({MODEL_NAME})")
    return data
