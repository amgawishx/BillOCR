"""The model prompt constants shared by the pipeline.

The three agent turn prompts: the branch-A format turn (FORMAT_PROMPT),
the branch-B collapse turn (COLLAPSE_PROMPT_*), and the compare/merge
turn (COMPARE_PROMPT_*). The OCR-side prompts live next to their backends
in billocr/backends/ (local_ocr.py). Prompts are assembled by
concatenation around values, never via .format() - the embedded JSON schema
contains literal brace characters.
"""

import json

from billocr.schemas.generators.json_generator import FlatSchema
from billocr.schemas.response_types import InvoiceResponse

SCHEMA = json.dumps(
    FlatSchema().generate(InvoiceResponse.__pydantic_core_schema__), ensure_ascii=False
)

FORMAT_PROMPT = (
    "Format the invoice OCR transcript "
    "below into one InvoiceResponse JSON object; reply with that JSON object "
        "only, no file and no commentary. Do the minimum the request needs: no "
        "writing code or files, and no tool calls beyond what this request names.\n\n"
    "Schema (the contract - never deviate, never add keys; a field absent or unreadable on the bill is null, never invented):\n"
    f"{SCHEMA}\n"
    "An item line that starts with a brand name - a maker's or house name, "
    "not a product description - is split there: the brand goes to the brand "
    "field and the rest of the line stays in name. A brand is only "
    "ever a name printed on the bill: never invented, never guessed.\n\n"
    "STRICT OUTPUT RULE: strictly follow the JSON schema - absolutely no other "
    "text, just the JSON output response. This is a headless API call: there "
    "is no user to talk to and no follow-up turn; your entire reply must be "
    "the InvoiceResponse JSON object and nothing else - no commentary, no "
    "explanations, no markdown fences, no file writes. If a tool is blocked, "
    "fails, or research runs long, still reply with the best JSON you can "
    "build from what you have - never prose.\n\n"
    "Transcript:\n"
)


COLLAPSE_PROMPT_HEAD = (
    "You are the final authority on this bill. You have the bill image plus two "
    "independent OCR readings of it. Triple-verify: read the image yourself and "
    "check both readings against it; where the readings disagree or garble, the "
    "image is ground truth - make the call yourself. For every printed "
    "barcode or identifier on the bill, use your web search to look up its product "
    "name before you answer; take the searched name when it is a real product "
    "name, otherwise keep the name printed on the bill. Then format the "
    "result into one InvoiceResponse JSON object; reply with that JSON "
    "object only, no file and no commentary. "
        "Do the minimum the request needs: no writing code or files, and no tool "
        "calls beyond what this request names.\n\n"
        "Schema (the contract - never deviate, never add keys; a field absent or "
        "unreadable on the bill is null, never invented):\n"
        f"{SCHEMA}\n"
        "An item line that starts with a brand name - a maker's or house name, "
        "not a product description - is split there: the brand goes to the brand "
        "field and the rest of the line stays in name. A brand is only "
        "ever a name printed on the bill - where a reading garbles it, the "
        "image is the source: never invented, never guessed.\n\n"
        "STRICT OUTPUT RULE: strictly follow the JSON schema - absolutely no other "
        "text, just the JSON output response. This is a headless API call: there "
        "is no user to talk to and no follow-up turn; your entire reply must be "
        "the InvoiceResponse JSON object and nothing else - no commentary, no "
        "explanations, no markdown fences, no file writes. If a tool is blocked, "
        "fails, or research runs long, still reply with the best JSON you can "
        "build from what you have - never prose.\n\n"
        "Remote OCR transcript (raw):\n"
)

COLLAPSE_PROMPT_ITEMS = "\n\nitems OCR per-line items (name + code):\n"


COMPARE_PROMPT_HEAD = (
    "Two independent pipelines processed the same bill and each produced a "
    "finalized InvoiceResponse JSON. You get only these two texts - no image; "
        "decide from the texts alone, except that a code the two pipelines disagree "
        "on is settled by the web search the rules below allow. Pipeline A is the deterministic "
    "OCR+arbitration pipeline; pipeline B is a single model turn that read the "
    "image itself and web-searched its codes.\n"
    "Produce ONE merged InvoiceResponse:\n"
    "- a field both agree on: keep it;\n"
    "- a field null on one side: take the other side's value;\n"
    "- a field with different values: keep the one that makes more sense - a real "
        "product name over an OCR garble, a size/quantity consistent with the rest of "
        "the row;\n"
        "- codes the two rows disagree on: web-search both and keep the one "
        "that returns a real product; if neither does, set the code to null;\n"
    "- item rows: align the two lists by code first (an exact match, then the "
        "closest character match), then by name; where both rows lack a code, align "
        "by name with unit_price only as a confirm, never as a key; keep "
        "every row that appears on either side when it is plausible, do not invent "
        "items, and do not drop a row just because only one pipeline saw it.\n"
    "Format the merged result into one "
        "InvoiceResponse JSON object; reply with that JSON object only, no file "
        "and no commentary. Do the minimum the request needs: no writing code or files, "
        "and no tool calls beyond what this request names.\n\n"
    "Schema (the contract - never deviate, never add keys; a field absent or "
    "unreadable is null, never invented):\n"
    f"{SCHEMA}\n\n"
    "STRICT OUTPUT RULE: strictly follow the JSON schema - absolutely no other "
    "text, just the JSON output response. This is a headless API call: there "
    "is no user to talk to and no follow-up turn; your entire reply must be "
    "the InvoiceResponse JSON object and nothing else - no commentary, no "
    "explanations, no merge rationale, no markdown fences, no file writes. "
    "If a tool is blocked, fails, or research runs long, still reply with the "
    "best JSON you can build from what you have - never prose.\n\n"
    "Pipeline A result:\n"
)

COMPARE_PROMPT_B = "\n\nPipeline B result:\n"
