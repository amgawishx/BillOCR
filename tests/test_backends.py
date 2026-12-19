"""Backend structural tests: parsers, validators, loop detection, media
encoding, retry/backoff semantics, the agent watchdog re-prompt, and dispatch
wiring. Every backend is faked; no model, network access, or GPU is required."""

import asyncio
import base64
import json
import time

import pytest

from billocr.backends import agent as agent_mod
from billocr.backends.dispatch import constructor
from billocr.backends.media import MIME_BY_EXT, data_uri_for
from billocr.backends.ocr_items import ITEM_ROW, _extract_items
from billocr.processing import text_request
from billocr.schemas.response_types import code_valid


# --- code_valid -------------------------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [
        ("abc", True),          # min length
        ("ab", False),          # below the schema bound
        ("1" * 64, True),       # max length
        ("1" * 65, False),      # above the schema bound
        ("  ab  ", False),      # strip-aware bound
        ("SKU-42-X", True),     # format-agnostic by design
        (None, False),
        (123, False),
    ],
)
def test_code_valid(value, expected):
    assert code_valid(value) is expected


# --- _extract_items ------------------------------------------------------------------

def test_extract_items_parses_price_rows_and_names():
    transcript = """
    store header noise
    12.50 2 6281009501492
    لبن كامل الدسم
    3.00 1 12
    خصم 5.00
    ثاني سطر اسم
    """
    items = _extract_items(transcript)
    assert len(items) == 2
    assert items[0] == {"name": "لبن كامل الدسم", "code": "6281009501492"}
    # "12" fails code_valid, so its code becomes None; the discount line
    # within the window is skipped and the name is taken from two lines below
    assert items[1] == {"name": "ثاني سطر اسم", "code": None}


def test_extract_items_skips_discount_lines_inside_window():
    transcript = "5.00 1 1112223334445\nخصم 5.00\nاسم المنتج\n"
    items = _extract_items(transcript)
    assert items[0]["name"] == "اسم المنتج"
    assert items[0]["code"] == "1112223334445"


def test_item_row_regex_shape():
    assert ITEM_ROW.match("12.50 2 6281009501492")
    assert ITEM_ROW.match(" 7 1 999 ")
    assert not ITEM_ROW.match("12.50 2")
    assert not ITEM_ROW.match("price 12.50 2 999")


# --- data_uri_for ---------------------------------------------------------------------

def test_data_uri_round_trip(tmp_path):
    img = tmp_path / "bill.PNG"
    payload = b"\x89PNG\r\n\x1a\n fake-but-bytes"
    img.write_bytes(payload)
    uri = data_uri_for(img)
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == payload


def test_data_uri_unknown_extension_falls_back_to_jpeg(tmp_path):
    p = tmp_path / "scan.zzz"
    p.write_bytes(b"x")
    assert data_uri_for(p).startswith("data:image/jpeg;base64,")


def test_mime_table_complete():
    for ext in ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "avif"):
        assert ext in MIME_BY_EXT


# --- agent watchdog re-prompt (faked client) -------------------------------------------------

class FakeAgentClient:
    def __init__(self, script):
        self.script = script  # shared by reference: consecutive attempts consume
        # entries sequentially from one scripted sequence, corresponding to
        # successive turns of a single session.
        self.closed = False
        self.prompts = []

    def close(self):
        self.closed = True

    class _Chat:
        def __init__(self, outer):
            self.outer = outer

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            outer = self.outer
            outer.prompts.append(kwargs["messages"][0]["content"][0]["text"])
            action = outer.script.pop(0)
            if isinstance(action, tuple):  # (sleep_seconds, exception)
                time.sleep(action[0])
                raise action[1]
            msg = type("M", (), {"content": action})()
            choice = type("C", (), {"message": msg})()
            return type("R", (), {"choices": [choice]})()

    @property
    def chat(self):
        return FakeAgentClient._Chat(self)


def test_agent_watchdog_stops_and_reprompts(monkeypatch):
    # AGENT_TIMEOUT=3 -> watchdog mark at 1.5s; attempt 1 stalls for 2 s, then
    # fails (as a socket termination would); attempt 2 must carry the
    # elapsed-time notice.
    monkeypatch.setattr(agent_mod, "AGENT_TIMEOUT", 3.0)
    clients = []
    # one scripted sequence shared by reference across the per-attempt clients:
    # attempt 1 stalls beyond the 50% budget mark and then fails; attempt 2
    # returns the answer.
    script = [(2.0, RuntimeError("socket closed")), "FINAL ANSWER"]

    def fake_load(timeout):
        c = FakeAgentClient(script)
        clients.append(c)
        return c

    monkeypatch.setattr(agent_mod, "load_agent", fake_load)
    monkeypatch.setenv("BILL_OCR_AGENT_KEY", "test-key")

    out = asyncio.run(agent_mod.agent_request(text_request("do the job")))
    assert out == "FINAL ANSWER"
    assert len(clients) == 2
    assert "TIME BUDGET NOTICE" in clients[1].prompts[0]
    # every turn carries the unattended-run directives at its head
    assert "unattended" in clients[0].prompts[0]
    # in-flight bookkeeping is cleared
    assert not agent_mod._inflight_agent


def test_agent_genuine_failure_propagates(monkeypatch):
    # within a 300s budget no watchdog can fire; such a failure is therefore
    # genuine.
    monkeypatch.setattr(agent_mod, "AGENT_TIMEOUT", 300.0)
    boom = RuntimeError("gateway said no")

    def fake_load(timeout):
        return FakeAgentClient([(0.0, boom)])

    monkeypatch.setattr(agent_mod, "load_agent", fake_load)
    monkeypatch.setenv("BILL_OCR_AGENT_KEY", "test-key")
    with pytest.raises(RuntimeError, match="gateway said no"):
        asyncio.run(agent_mod.agent_request(text_request("do the job")))


def test_agent_missing_key_raises_at_call_time(monkeypatch):
    monkeypatch.delenv("BILL_OCR_AGENT_KEY", raising=False)
    with pytest.raises(ValueError, match="BILL_OCR_AGENT_KEY"):
        agent_mod.load_agent()


# --- dispatch ----------------------------------------------------------------------------

def _mk(tag):
    async def call(request, *args, **kwargs):
        return tag

    return call


def test_dispatch_routes_each_provider(monkeypatch):
    import billocr.backends.agent as a
    import billocr.backends.local_ocr as lo
    import billocr.backends.names as nm
    import billocr.backends.ocr_items as oi

    monkeypatch.setattr(a, "agent_request", _mk("agent"))
    monkeypatch.setattr(lo, "local_ocr_request", _mk("local_ocr"))
    monkeypatch.setattr(oi, "ocr_items_request", _mk("ocr_items"))
    monkeypatch.setattr(nm, "names_request", _mk("names"))

    async def run_all():
        return [
            await constructor(text_request("x"), p)
            for p in ("agent", "local_ocr", "ocr_items", "names")
        ]

    assert asyncio.run(run_all()) == ["agent", "local_ocr", "ocr_items", "names"]


def test_dispatch_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unrecognized provider"):
        asyncio.run(constructor(text_request("x"), "not-a-provider"))  # type: ignore[arg-type]