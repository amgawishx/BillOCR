"""Response contract: one extracted document and its line items.

General-purpose on purpose: field names are domain-neutral and every field
is nullable - a line can lack any of them, null = absent, never invented.
The schema is the pipeline's single contract: the prompts embed its
generated JSON Schema (schemas/generators/json_generator.py) and every
stage validates against it. The fields adapt to the target document type;
the mechanics (salvage, pairing, lookup, merge) follow whatever the
contract specifies.
"""

from typing import Annotated

from pydantic import BaseModel, StringConstraints

# A printed identifier in ANY format (EAN/UPC barcode, SKU, QR payload...):
# kept permissive on purpose - shape-specific checks (the EAN-13
# check-digit arbitration) fire only on shapes they recognize.
Code = Annotated[str, StringConstraints(min_length=3, max_length=64)]


class Item(BaseModel):
    """One line item of a document."""

    # Every field nullable: an OCR'd line can lack any of them,
    # null = absent, never invented
    brand: str | None = None
    name: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    total_price: float | None = None
    code: Code | None = None


class InvoiceResponse(BaseModel):
    """Top-level result: document header fields + line items."""

    name: str | None  # document reference / label
    date: str | None
    issuer: str | None  # merchant / company that issued the document
    items: list[Item]
    total: float | None  # grand total as printed (informational)


def code_valid(code) -> bool:
    """Returns True for any plausible printed identifier: a non-empty string
    within the schema's bounds. Format-agnostic deliberately - the model
    garbles small-print codes, and strict validation would null values that
    are in fact valid; shape-specific checks (check_digit_ok) gate their own
    arbitrations."""
    return isinstance(code, str) and 3 <= len(code.strip()) <= 64
