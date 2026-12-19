"""The data contract: FlatSchema output, field constraints, nullability,
round-trips, and the request-shape literals."""

import json

import pytest
from pydantic import ValidationError

from billocr.schemas.generators.json_generator import FlatSchema
from billocr.schemas.request_types import (
    ImageRequest,
    ImageRequestContent,
    OpenAIRequest,
    OpenAIRequestContent,
)
from billocr.schemas.response_types import InvoiceResponse, Item


def test_flat_schema_is_flat_and_complete():
    schema = json.dumps(
        FlatSchema().generate(InvoiceResponse.__pydantic_core_schema__), ensure_ascii=False
    )
    assert '"$ref"' not in schema  # every reference resolved inline
    assert '"$defs"' not in schema  # and the defs block dropped
    doc = json.loads(schema)
    assert doc["type"] == "object"
    for prop in ("name", "date", "issuer", "items", "total"):
        assert prop in doc["properties"], prop
    assert doc["properties"]["items"]["type"] == "array"
    assert "required" in doc and "items" in doc["required"]


@pytest.mark.parametrize("bad", ["ab", "a" * 65, "", 123])
def test_code_constraints_reject(bad):
    # short/empty strings fall below the bound; numbers are not strings
    with pytest.raises(ValidationError):
        Item(**{"code": bad})


def test_code_accepts_valid_forms():
    assert Item(code="abc").code == "abc"
    assert Item(code="SKU-42-XL").code == "SKU-42-XL"
    assert Item().code is None  # absent = null, never invented


def test_every_item_field_nullable_by_default():
    item = Item()
    for field in ("brand", "name", "quantity", "unit_price", "total_price", "code"):
        assert getattr(item, field) is None, field


def test_invoice_header_fields_nullable_items_required():
    resp = InvoiceResponse(name=None, date=None, issuer=None, items=[], total=None)
    assert resp.items == [] and resp.total is None
    with pytest.raises(ValidationError):
        InvoiceResponse(name=None, date=None, issuer=None)  # items missing


def test_unicode_round_trip():
    resp = InvoiceResponse(
        name="فاتورة", date="12/11/2026", issuer="متجر", total=25.49,
        items=[Item(brand="نادك", name="لبن كامل الدسم", quantity=2,
                    unit_price=6.25, total_price=12.5, code="6281009501492")],
    )
    again = InvoiceResponse.model_validate_json(resp.model_dump_json())
    assert again == resp
    assert again.items[0].name == "لبن كامل الدسم"


# --- request shapes ---------------------------------------------------------------------

def test_openai_request_content_requires_every_field():
    with pytest.raises(ValidationError):
        OpenAIRequestContent(type="text", text="hi")  # image/image_url missing


def test_openai_request_role_literal():
    with pytest.raises(ValidationError):
        OpenAIRequest(role="assistant", content=[])


def test_image_request_content_type_literal():
    with pytest.raises(ValidationError):
        ImageRequestContent(type="something-else", image="x.png")
    req = ImageRequest(role="user", content=[ImageRequestContent(type="yolos", image="x.png")])
    assert req.content[0].image == "x.png"