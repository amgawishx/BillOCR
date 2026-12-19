"""The shared processing flow: JSON salvage, validation, code attach /
arbitration, name refinement, branch-A tail wiring."""

import asyncio
import threading

import pytest
from pydantic import ValidationError

from billocr.processing import (
    Handoff,
    _agent_name,
    _word_disjoint,
    _words,
    apply_names,
    attach_codes,
    check_digit_ok,
    extract_json,
    image_request,
    refine_name,
    resolve_name,
    search_resolve,
    text_request,
    validate_invoice,
)
from billocr.schemas.response_types import InvoiceResponse, Item


def make_resp(items=None, **header):
    fields = {"name": None, "date": None, "issuer": None, "items": items or [], "total": None}
    fields.update(header)
    return InvoiceResponse(**fields)


# --- extract_json ---------------------------------------------------------------

def test_extract_json_plain():
    assert extract_json('{"a": 1}') == '{"a": 1}'


def test_extract_json_fenced_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nDone') == '{"a": 1}'
    assert extract_json('prefix {"a": {"b": 2}} suffix') == '{"a": {"b": 2}}'


def test_extract_json_no_braces_returns_input():
    assert extract_json("no json here") == "no json here"


# --- validate_invoice ------------------------------------------------------------

def test_validate_invoice_valid():
    resp = validate_invoice('{"name": null, "date": null, "issuer": "X", "items": [], "total": null}')
    assert resp.issuer == "X"


def test_validate_invoice_nulleds_out_of_bounds_code():
    js = (
        '{"name": null, "date": null, "issuer": null, "total": null,'
        ' "items": [{"code": "' + "1" * 65 + '", "name": "x"}]}'
    )
    resp = validate_invoice(js)
    assert resp.items[0].code is None
    assert resp.items[0].name == "x"


def test_validate_invoice_still_raises_on_real_errors():
    with pytest.raises(ValidationError):
        validate_invoice('{"nope": true}')


# --- check_digit_ok --------------------------------------------------------------

@pytest.mark.parametrize(
    "code,expected",
    [
        ("4006381333931", True),   # published valid EAN-13 test value
        ("5901234123457", True),   # published valid EAN-13 test value
        ("4006381333932", False),  # last digit broken
        ("12345", False),          # wrong length
        ("abcdefghijklm", False),  # not digits
        ("", False),
    ],
)
def test_check_digit(code, expected):
    assert check_digit_ok(code) is expected


# --- attach_codes ------------------------------------------------------------------

def test_attach_equal_counts_index_pairs_without_word_gate():
    # Two OCR readings of one garbled line yield disjoint token sets; when
    # the counts are equal, pairing proceeds by trusted index order (a rule
    # carried over from the parent project's accumulated experience).
    resp = make_resp([Item(name=None)])
    lines = [{"name": "!!?? %%##", "code": "6281009501492"}]
    attach_codes(resp, lines)
    assert resp.items[0].code == "6281009501492"
    assert resp.items[0].name == "!!?? %%##"


def test_attach_unequal_counts_overlap_best_score_first():
    # When the counts differ, the overlap pass applies: the strongest word
    # association claims its row even where a weaker association sorts
    # earlier, and the distractor row (neither code nor shared words) remains
    # unpaired.
    resp = make_resp([Item(name="Vollfett Milch"), Item(name="Butter")])
    lines = [
        {"name": "Butter Extra", "code": "1111111111111"},
        {"name": "Milch Vollfett 1L", "code": "2222222222222"},
        {"name": " unrelated soup ", "code": None},
    ]
    attach_codes(resp, lines)
    assert resp.items[0].code == "2222222222222"  # shares two words
    assert resp.items[1].code == "1111111111111"  # shares one word


def test_attach_near_barcode_round_with_check_digit_arbitration():
    valid = "4006381333931"
    broken = "4006381333932"  # one character apart, fails the check digit
    resp = make_resp([Item(name=" unrelated soup ", code=broken)])
    lines = [{"name": "disjoint garbage", "code": valid}]
    attach_codes(resp, lines)
    # No word overlap exists, so the near-barcode round pairs the two codes
    # and the check digit selects the valid reading.
    assert resp.items[0].code == valid


def test_attach_keeps_agent_code_when_it_passes_and_line_fails():
    valid = "4006381333931"
    broken = "4006381333932"
    resp = make_resp([Item(name="soup", code=valid)])
    lines = [{"name": "garbage", "code": broken}]
    attach_codes(resp, lines)
    assert resp.items[0].code == valid  # a valid reading is never demoted


def test_attach_restores_name_only_when_item_lacks_one():
    resp = make_resp([Item(name="kept", code=None)])
    lines = [{"name": "from line", "code": "1234567890123"}]
    attach_codes(resp, lines)
    assert resp.items[0].name == "kept"
    assert resp.items[0].code == "1234567890123"


# --- name refinement ----------------------------------------------------------------

def test_words_and_disjoint():
    assert _words("Milch 1L, ab") == {"milch"}
    assert _word_disjoint("Milch", "Butter")
    assert not _word_disjoint("Milch Full Fat", "Butter Milch")


@pytest.mark.parametrize(
    "raw", ["DuckDuckGo search results", "Learn More", "تعلم المزيد", "404 not found", "No results"]
)
def test_refine_name_rejects_junk(raw):
    assert refine_name(raw, "Milch") == ""


def test_refine_name_rejects_disjoint_product():
    assert refine_name("Some Other Product", "Milch Vollfett") == ""


def test_refine_name_strips_prompt_echo_and_keeps_overlapping():
    assert refine_name("name: Milch Vollfett 1L", "Milch") == "Milch Vollfett 1L"
    assert refine_name("Milch Vollfett", None) == "Milch Vollfett"


def test_agent_name_lookup():
    resp = make_resp([Item(name="A", code="111"), Item(name=None, code="222")])
    assert _agent_name(resp, "111") == "A"
    assert _agent_name(resp, "222") is None
    assert _agent_name(None, "111") is None


def test_apply_names_replaces_by_code():
    resp = make_resp([Item(name="old", code="111"), Item(name="keep", code=None)])
    apply_names(resp, {"111": "verified name", "": "ignored"})
    assert resp.items[0].name == "verified name"
    assert resp.items[1].name == "keep"


# --- request builders / handoff -------------------------------------------------------

def test_text_and_image_request_shapes():
    from pathlib import Path

    t = text_request("hello")
    assert t.role == "user" and t.content[0].type == "text" and t.content[0].text == "hello"
    p = Path("C:/x/y.png")
    i = image_request(p)
    assert i.content[0].type == "image" and i.content[0].image == str(p)


def test_handoff_put_wait():
    h = Handoff()
    h.put(make_resp())
    h.wait()  # prefilled: returns immediately
    assert h.resp is not None and h.error is None
    h2 = Handoff()
    result = {}
    threading.Thread(target=lambda: (h2.wait(), result.__setitem__("done", True))).start()
    h2.put(error=RuntimeError("branch A died"))
    deadline = __import__("time").monotonic() + 2
    while not result.get("done") and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.01)
    assert result["done"] and isinstance(h2.error, RuntimeError)


# --- branch-A tail (web titles -> names model) ------------------------------------------

def test_search_resolve_wires_titles_into_the_names_model(monkeypatch):
    import billocr.processing as ip

    async def fake_search(codes):
        return {c: [f"title for {c}"] for c in codes}

    seen = {}

    async def fake_constructor(request, provider):
        assert provider == "names"
        seen["data"] = request.content[0].text
        return "name: Milch Vollfett 1L"

    monkeypatch.setattr(ip, "exact_web_search", fake_search)
    monkeypatch.setattr(ip, "constructor", fake_constructor)

    handoff = Handoff()
    handoff.put(make_resp([Item(name="Milch Vollfett", **{"code": "6281009501492"})]))
    names = asyncio.run(search_resolve(["6281009501492"], handoff))
    # The refined name shares words with the printed agent name and is
    # therefore retained.
    assert names["6281009501492"] == "Milch Vollfett 1L"
    # The injected agent name is included in the aggregation data.
    assert "Milch Vollfett" in seen["data"]


def test_resolve_name_empty_data_short_circuits(monkeypatch):
    import billocr.processing as ip

    async def boom(request, provider):
        raise AssertionError("names model must not be called for empty data")

    monkeypatch.setattr(ip, "constructor", boom)
    assert asyncio.run(resolve_name([], None)) == ""


# --- bounded retry on unusable agent replies ----------------------------------------------

GOOD_INVOICE = (
    '{"name": null, "date": null, "issuer": null, "total": null, "items": []}'
)


def test_unparseable_agent_reply_is_retried_once(monkeypatch):
    """The live-run failure mode: an empty/garbled gateway body costs one
    bounded retry, and the second reply yields the record."""
    import asyncio

    import billocr.processing as proc

    calls = []

    async def flaky(request, provider):
        calls.append(provider)
        return "gateway returned nothing usable" if len(calls) == 1 else GOOD_INVOICE

    monkeypatch.setattr(proc, "constructor", flaky)
    resp = asyncio.run(proc.collapse_turn("bill.jpg", "transcript", "[]"))
    assert len(calls) == 2
    assert isinstance(resp, proc.InvoiceResponse)
    assert resp.items == []


def test_retry_is_bounded_at_exactly_one_attempt(monkeypatch):
    """Two consecutive unusable replies propagate the failure - the retry is
    bounded, never a loop."""
    import asyncio
    import json as _json

    import pytest

    import billocr.processing as proc

    calls = []

    async def always_bad(request, provider):
        calls.append(1)
        return ""

    monkeypatch.setattr(proc, "constructor", always_bad)
    with pytest.raises(_json.JSONDecodeError):
        asyncio.run(proc.collapse_turn("bill.jpg", "t", "[]"))
    assert len(calls) == 2


def test_schema_invalid_but_parseable_reply_also_retried(monkeypatch):
    """A well-formed JSON payload that fails schema validation (salvage
    unable to repair) belongs to the same retry class."""
    import asyncio

    import billocr.processing as proc

    calls = []

    async def bad_then_good(request, provider):
        calls.append(1)
        return '{"items": "not-a-list"}' if len(calls) == 1 else GOOD_INVOICE

    monkeypatch.setattr(proc, "constructor", bad_then_good)
    resp = asyncio.run(proc.collapse_turn("bill.jpg", "t", "[]"))
    assert len(calls) == 2
    assert isinstance(resp, proc.InvoiceResponse)

def test_validate_invoice_wrong_shape_reraises_validation_error():
    """Review-round regression: a parseable but wrong-shaped reply (top-level
    list, bare scalar, non-list items field) must re-raise the ORIGINAL
    schema rejection - the class agent_json_turn retries - instead of crashing
    the salvage loop with AttributeError/TypeError."""
    from pydantic import ValidationError

    from billocr.processing import validate_invoice

    for bad in ('[1, 2, 3]', '"bare string"', "5", '{"items": 5}', '{"items": "x"}'):
        try:
            validate_invoice(bad)
        except ValidationError:
            pass
        else:
            raise AssertionError(f"{bad!r} accepted or escaped as another exception")
