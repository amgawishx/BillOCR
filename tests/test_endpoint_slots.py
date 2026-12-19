"""Endpoint-transport routing for the model slots.

Covers the value-shape detection, each slot's endpoint branch (faked
endpoint clients - fully offline), the replica sentinels, and the explicit
output-contract prompt the items endpoint uses when the request carries no
instruction. Local-mode behavior is unchanged and covered elsewhere.
"""

import asyncio
import json

from billocr.backends.openai_compat import is_endpoint
from billocr.processing import image_request, text_request


def test_is_endpoint_truth_table():
    assert is_endpoint("https://api.example.com/v1")
    assert is_endpoint(" http://localhost:8080/v1 ")
    assert not is_endpoint("")
    assert not is_endpoint(None)
    assert not is_endpoint("C:\\models\\nuqta")
    assert not is_endpoint("Qwen/Qwen3.5-0.8B")
    assert not is_endpoint("/home/y/models/x")
    assert not is_endpoint("SalahALHaismawi/Nuqta-Arabic-OCR-0.8B")


def _bill(tmp_path):
    img = tmp_path / "bill.jpeg"
    img.write_bytes(b"\xff\xd8\xff junk-but-extension-valid")
    return img


def test_names_slot_routes_to_endpoint(monkeypatch):
    import billocr.backends.names as nm

    monkeypatch.setattr(nm, "NAMES_MODEL_ID", "https://slot.test/v1")
    seen = {}

    def fake_chat(base_url, messages, label):
        seen["base"] = base_url
        seen["label"] = label
        seen["text"] = messages[0]["content"][0]["text"]
        return "name: aggregated milk"

    monkeypatch.setattr(nm, "endpoint_chat", fake_chat)
    out = nm._names_transcribe(text_request("لبن 5.00\nخبز 2.00"))
    assert seen["base"] == "https://slot.test/v1"
    assert seen["label"] == "names slot"
    assert "لبن" in seen["text"], "the data must ride inside the wrapping instruction"
    assert out == "name: aggregated milk"
    # endpoint mode never attempts an in-process load
    assert nm.load_names() == (None, None)


def test_items_slot_endpoint_parses_through_the_shared_contract(monkeypatch, tmp_path):
    import billocr.backends.ocr_items as oi

    monkeypatch.setattr(oi, "OCR_ITEMS_MODEL_ID", "https://slot.test/v1")
    seen = {}

    def fake_chat(base_url, messages, label):
        content = messages[0]["content"]
        seen["types"] = [c["type"] for c in content]
        seen["prompt"] = content[-1]["text"]
        return "12.50 2 6281009501492\nلبن\n"

    monkeypatch.setattr(oi, "endpoint_chat", fake_chat)
    out = asyncio.run(oi.ocr_items_request(image_request(_bill(tmp_path))))
    items = json.loads(out)
    assert items and items[0]["code"] == "6281009501492"
    assert items[0]["name"] == "لبن"
    assert "image_url" in seen["types"], "the photograph travels as a data URI part"
    assert seen["prompt"] == oi.ITEMS_ENDPOINT_PROMPT, (
        "a text-less request must fall back to the explicit parse contract"
    )


def test_replica_loader_returns_sentinels_in_endpoint_mode(monkeypatch):
    import billocr.backends.ocr_items as oi

    monkeypatch.setattr(oi, "OCR_ITEMS_MODEL_ID", "https://slot.test/v1")
    assert oi.load_ocr_items_replicas(2) == [(None, None), (None, None)]
    assert oi.load_ocr_items_replicas(0) == [(None, None)]


def test_transcript_slot_endpoint_path(monkeypatch, tmp_path):
    import billocr.backends.local_ocr as lo

    monkeypatch.setattr(lo, "LOCAL_OCR_MODEL_ID", "https://slot.test/v1")
    seen = {}

    def fake_chat(base_url, messages, label):
        seen["base"] = base_url
        seen["label"] = label
        content = messages[0]["content"]
        seen["types"] = [c["type"] for c in content]
        seen["prompt"] = content[-1]["text"]
        return "متجر تجريبي\nفاتورة"

    monkeypatch.setattr(lo, "endpoint_chat", fake_chat)
    out = asyncio.run(lo.local_ocr_request(image_request(_bill(tmp_path))))
    assert out == "متجر تجريبي\nفاتورة"
    assert seen["base"] == "https://slot.test/v1"
    assert seen["label"] == "transcript slot"
    assert "image_url" in seen["types"]
    assert seen["prompt"] == lo.LOCAL_OCR_PROMPT, "built-in instruction fallback"


def test_endpoint_chat_plumbing_and_bounds(monkeypatch):
    """The shared transport body itself: credential fallback, model and
    message plumbing, the bounded retry policy, and client release - verified
    against a stubbed openai module (no network, no SDK required)."""
    import sys
    import types

    from billocr.backends import openai_compat as oc

    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            msg = types.SimpleNamespace(content="ok-text")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

        def close(self):
            captured["closed"] = True

    fake_module = types.ModuleType("openai")
    fake_module.OpenAI = lambda **kw: FakeClient(**kw)
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    monkeypatch.delenv("BILL_OCR_ENDPOINT_KEY", raising=False)
    monkeypatch.delenv("BILL_OCR_ENDPOINT_MODEL", raising=False)

    out = oc.endpoint_chat(
        "http://slot.test/v1", [{"role": "user", "content": "hi"}], "test slot"
    )
    assert out == "ok-text"
    assert captured["client"]["base_url"] == "http://slot.test/v1"
    assert captured["client"]["api_key"] == "not-needed", "unconfigured credential fallback"
    assert captured["client"]["timeout"] == oc.ENDPOINT_TIMEOUT
    assert captured["client"]["max_retries"] == 0
    assert captured["model"] == ""
    assert captured["messages"] == [{"role": "user", "content": "hi"}]
    assert captured.get("closed") is True, "the per-call client must be released"
