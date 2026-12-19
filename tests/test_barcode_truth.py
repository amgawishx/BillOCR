"""Barcode-truth arbitration and the pixel-scan engine surface.

Two layers are under test:
1. apply_barcode_truth - the repair-only arbitration rules (pure logic with
   injected decoded lists; no decoder required).
2. decode_barcodes - the actual engine surface: the bundled OpenCV detector
   decodes a spec-faithful synthetic EAN-13 within its measured working band
   (rendered with native thin modules); a missing or unusable engine degrades
   to [] rather than raising (CI installs no cv2, hence the skip guard).
"""

import json

import pytest

from billocr.backends.barcodes import _dedupe, decode_barcodes
from billocr.processing import apply_barcode_truth
from billocr.schemas.response_types import InvoiceResponse, Item

VALID = "4006381333931"     # published valid EAN-13
BROKEN = "4006381333932"    # differs by one character; fails the check digit
OTHER_VALID = "5901234123457"


def make_resp(*codes):
    return InvoiceResponse(
        name=None, date=None, issuer=None, total=None,
        items=[Item(name=f"item {i}", **{"code": c}) for i, c in enumerate(codes)],
    )


# --- 1. arbitration rules ---------------------------------------------------------

def test_repairs_broken_code_from_pixel_truth():
    resp = make_resp(BROKEN)
    fixes = apply_barcode_truth(resp, [VALID])
    assert fixes == 1
    assert resp.items[0].code == VALID


def test_exact_match_confirms_without_change():
    resp = make_resp(VALID)
    assert apply_barcode_truth(resp, [VALID, OTHER_VALID]) == 0
    assert resp.items[0].code == VALID


def test_valid_but_different_code_is_never_demoted():
    # two barcodes on one bill is normal; a passing check digit outranks fuzzy
    # disagreement even when a decoded value sits within edit distance
    resp = make_resp(VALID)
    near_other = "4006381333931"[:12] + "0"  # differs in the last character only; still no repair
    assert apply_barcode_truth(resp, [near_other, OTHER_VALID]) == 0
    assert resp.items[0].code == VALID


def test_candidate_must_pass_the_check_digit_itself():
    resp = make_resp(BROKEN)
    bad_candidate = "4006381333933"  # one character from BROKEN, yet itself invalid
    assert apply_barcode_truth(resp, [bad_candidate]) == 0
    assert resp.items[0].code == BROKEN


def test_ambiguous_near_candidates_do_not_fire():
    # Two decoded values each lie within one character of the item code: with
    # no unambiguous candidate, no repair is performed (conservative rule).
    resp = make_resp("1234567890123")
    assert apply_barcode_truth(resp, ["1234567890124", "1234567890133"]) == 0
    assert resp.items[0].code == "1234567890123"


def test_null_codes_are_never_injected():
    resp = make_resp(None)
    fixes = apply_barcode_truth(resp, [VALID])
    assert fixes == 0
    assert resp.items[0].code is None
    assert len(resp.items) == 1  # nothing invented


def test_empty_decoded_is_a_noop():
    resp = make_resp(BROKEN)
    assert apply_barcode_truth(resp, []) == 0
    assert apply_barcode_truth(resp, ["", "  "]) == 0
    assert resp.items[0].code == BROKEN


def test_dedupe_strips_and_preserves_order():
    assert _dedupe([" b ", "a", "", "b", None, "a"]) == ["b", "a"]


# --- 2. engine surface -------------------------------------------------------------

L = {"0": "0001101", "1": "0011001", "2": "0010011", "3": "0111101", "4": "0100011",
     "5": "0110001", "6": "0101111", "7": "0111011", "8": "0110111", "9": "0001011"}
R = {"0": "1110010", "1": "1100110", "2": "1101100", "3": "1000010", "4": "1011100",
     "5": "1001110", "6": "1010000", "7": "1000100", "8": "1001000", "9": "1110100"}
G = {d: c[::-1] for d, c in R.items()}
PARITY = {  # exact Wikipedia table, cross-checked line-by-line 2026-12-18
    "0": "LLLLLL", "1": "LLGLGG", "2": "LLGGLG", "3": "LLGGGL", "4": "LGLLGG",
    "5": "LGGLLG", "6": "LGGGLL", "7": "LGLGLG", "8": "LGLGGL", "9": "LGGLGL",
}


def render_ean13(ean: str, mod: int = 2, quiet_mod: int = 15, data_h: int = 90,
                 guard_extra: int = 30):
    """Spec-faithful EAN-13 bitmap (extended guards; thin native modules fall
    within the bundled detector's measured working band)."""
    bits = "101"
    par = PARITY[ean[0]]
    for i, d in enumerate(ean[1:7]):
        bits += (L if par[i] == "L" else G)[d]
    bits += "01010"
    for d in ean[7:]:
        bits += R[d]
    bits += "101"
    guards = [(0, 3), (45, 50), (92, 95)]
    qpx = quiet_mod * mod
    img = __import__("numpy").full(
        (data_h + guard_extra + qpx // 2, len(bits) * mod + 2 * qpx), 255, "uint8"
    )
    top, x0 = qpx // 2, qpx
    for i, ch in enumerate(bits):
        if ch == "1":
            x = x0 + i * mod
            bottom = top + data_h + (guard_extra if any(a <= i < b for a, b in guards) else 0)
            img[top:bottom, x : x + mod] = 0
    return img


def test_decode_barcodes_reads_synthetic_ean13(tmp_path):
    cv2 = pytest.importorskip("cv2", reason="pixel scanning needs the [local] extra")
    if not hasattr(cv2, "barcode"):
        pytest.skip("this OpenCV build has no cv2.barcode")
    png = tmp_path / "synthetic.png"
    ok_write = __import__("cv2").imwrite(str(png), render_ean13(VALID))
    assert ok_write
    got = decode_barcodes(png)
    assert VALID in got, f"engine missed the synthetic EAN-13: {got}"


def test_decode_barcodes_never_raises_on_junk(tmp_path):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image at all")
    assert decode_barcodes(junk) == []  # regardless of engine state: [] or decoded hits, never an exception