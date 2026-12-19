"""Pipeline gating: the early-start schedule.

Branch A begins as soon as the transcript arrives - its format turn overlaps
the still-running items decode - while branch B retains the original
both-ready behavior (it awaits the same items value before starting its
clock). These tests verify both the overlap and the failure-path
equivalences: the items side reaches branch A through a future resolved with
either the reading or its exception object, so every degradation mode of the
original both-ready gate (failed transcript / failed items reader / both
failed) behaves identically.

All model/browser backends are faked; the suite runs offline and
deterministically, taking approximately 2 s in total.
"""

import asyncio
import json
import time
from pathlib import Path

import pytest
from openpyxl import load_workbook

from billocr import pipeline
from billocr.prompts import COMPARE_PROMPT_HEAD, COLLAPSE_PROMPT_HEAD, FORMAT_PROMPT
from test_xlsx import build_workbook

CODE = "6281009501492"
EMPTY_RESP = json.dumps(
    {"name": None, "date": "12/11/2026", "issuer": "Test Store",
     "total": 7.0, "items": []},
    ensure_ascii=False,
)
ITEMS_PAYLOAD = json.dumps(
    [{"name": "لبن", "code": CODE}, {"name": "خبز", "code": None}], ensure_ascii=False
)


def resp_json(name0, name1=None, issuer="Test Store"):
    """A schema-valid InvoiceResponse JSON string with distinguishable names."""
    items = [
        {"brand": None, "name": name0, "quantity": 1.0, "unit_price": 5.0,
         "total_price": 5.0, "code": CODE},
    ]
    if name1:
        items.append(
            {"brand": None, "name": name1, "quantity": 1.0, "unit_price": 2.0,
             "total_price": 2.0, "code": None}
        )
    return json.dumps(
        {"name": None, "date": "12/11/2026", "issuer": issuer,
         "total": 7.0, "items": items},
        ensure_ascii=False,
    )


def patch_backends(monkeypatch, *, events=None, transcript_delay=0.0,
                   transcript_raises=None, items_delay=0.0, items_raises=None,
                   items_payload=ITEMS_PAYLOAD, compare_raises=None,
                   agent_empty=False, empty_branch=None, prompts=None,
                   single_item_branch=None, agent_raise_on=None):
    """Fakes every backend reachable by the engine and records timed events."""
    import billocr.backends.agent as agent_mod
    import billocr.backends.local_ocr as lo_mod
    import billocr.backends.names as names_mod
    import billocr.backends.ocr_items as oi_mod
    import billocr.processing as proc

    def note(label):
        if events is not None:
            events.append((label, time.monotonic()))

    async def fake_transcript(request):
        """The transcript-slot fake: the in-process local reader is the only
        transport, so one fake serves every gating scenario."""
        if transcript_delay:
            await asyncio.sleep(transcript_delay)
        if transcript_raises:
            raise transcript_raises
        note("transcript_done")
        return "متجر تجريبي\nفاتورة\nلبن 5.00\nخبز 2.00"

    async def fake_items(request, replica=None):
        note("items_start")
        if items_delay:
            await asyncio.sleep(items_delay)
        if items_raises:
            raise items_raises
        note("items_done")
        return items_payload

    def route(text):
        if prompts is not None:
            prompts.append(text)
        if text.startswith(FORMAT_PROMPT):
            note("fmt_start")
            if agent_raise_on == "fmt":
                raise ConnectionError("gateway refused the format turn")
            if agent_empty or empty_branch == "a":
                return EMPTY_RESP
            if single_item_branch == "a":
                return resp_json("Milk A")  # one item only: count-asymmetry probe
            return resp_json("Milk A", "Bread A")
        if text.startswith(COLLAPSE_PROMPT_HEAD):
            note("collapse_start")
            if agent_empty or empty_branch == "b":
                return EMPTY_RESP
            return resp_json("Milk B", "Bread B")
        if text.startswith(COMPARE_PROMPT_HEAD):
            if compare_raises:
                raise compare_raises
            note("compare_start")
            return EMPTY_RESP if agent_empty else resp_json("Milk Merged", "Bread Merged")
        raise AssertionError(f"unrouted agent prompt: {text[:80]!r}")

    async def fake_agent(request):
        return route(request.content[0].text)

    async def fake_constructor(request, provider):
        if provider == "names":
            return "name: milk product"
        return route(request.content[0].text)

    async def fake_search(codes):
        return {c: [f"title {c}"] for c in codes}

    monkeypatch.setattr(lo_mod, "local_ocr_request", fake_transcript)
    monkeypatch.setattr(oi_mod, "load_ocr_items_replicas", lambda n=1: [(None, None)] * n)
    monkeypatch.setattr(oi_mod, "ocr_items_request", fake_items)
    monkeypatch.setattr(agent_mod, "agent_request", fake_agent)
    monkeypatch.setattr(agent_mod, "load_agent", lambda timeout=0.0: object())
    monkeypatch.setattr(names_mod, "load_names", lambda: (None, None))
    monkeypatch.setattr(proc, "constructor", fake_constructor)
    monkeypatch.setattr(proc, "exact_web_search", fake_search)
    monkeypatch.setattr(pipeline, "vram_free_mb", lambda: None)


@pytest.fixture
def workdir(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "bill.jpg").write_bytes(b"not-really-a-jpeg-the-backends-are-faked")
    target = build_workbook(tmp_path / "target.xlsx")
    return imgs, target


def timing_line(target):
    tj = target.with_name(target.stem + "_timings.jsonl")
    lines = [json.loads(l) for l in tj.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1, f"expected exactly one timing line, got {len(lines)}"
    return lines[0]


# --- the early-start optimization ------------------------------------------------------

def test_format_turn_overlaps_the_items_decode(monkeypatch, workdir):
    """The principal benefit: when the items decode is slow, branch A's format
    turn must begin before the items reading completes."""
    events = []
    patch_backends(monkeypatch, events=events, items_delay=0.8)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    labels = [label for label, _ in events]
    assert rc == 0
    assert "fmt_start" in labels and "items_done" in labels
    assert labels.index("fmt_start") < labels.index("items_done"), (
        "format turn did not overlap the items decode - early-start regressed"
    )
    rec = timing_line(target)
    assert rec["status"].startswith("merged"), rec
    wb = load_workbook(target)
    names = [wb["Items"].cell(row=r, column=3).value for r in range(2, 4)]
    assert names == ["Milk Merged", "Bread Merged"], "the merged payload must stand"


def test_items_first_arrival_still_merges(monkeypatch, workdir):
    """The complementary arrival order: the items reading arrives first and
    the transcript follows later, exercising the concrete-value spawn path;
    everything downstream remains identical. Wiring regression pinned here
    (review round 1): the spawn must hand branch B the ITEMS reading, never
    the transcript that triggered the launch."""
    events, prompts = [], []
    patch_backends(monkeypatch, events=events, prompts=prompts, transcript_delay=0.5)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    labels = [label for label, _ in events]
    assert rc == 0
    assert labels.index("items_done") < labels.index("fmt_start")
    rec = timing_line(target)
    assert rec["status"].startswith("merged"), rec
    assert "a_error" not in rec and "b_error" not in rec, rec
    collapse = [p for p in prompts if p.startswith(COLLAPSE_PROMPT_HEAD)]
    assert len(collapse) == 1
    assert ITEMS_PAYLOAD in collapse[0], "the collapse prompt must carry the items reading"


# --- failure-path equivalence (original both-ready gate semantics preserved) -------------

def test_items_death_flows_through_as_a_value(monkeypatch, workdir):
    """Failed items reader: branch A continues with empty item rows (marker
    path) while branch B substitutes its failure marker; the image is still
    merged."""
    patch_backends(monkeypatch, items_raises=RuntimeError("replica OOM mid-decode"))
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    assert timing_line(target)["status"].startswith("merged")
    wb = load_workbook(target)
    assert wb["Items"].cell(row=2, column=3).value == "Milk Merged"


def test_both_readings_dead_skips_with_both_errors(monkeypatch, workdir):
    """Failed transcript and failed items reader: the image is skipped with
    both errors recorded and no row written - identical to the pre-early-start
    contract."""
    patch_backends(
        monkeypatch,
        transcript_raises=ConnectionError("endpoint wedged"),
        items_raises=ValueError("replica gone"),
    )
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    rec = timing_line(target)
    assert rc == 0
    assert rec["status"].startswith("skipped"), rec
    assert "A:" in rec["status"] and "B:" in rec["status"]
    wb = load_workbook(target)
    assert wb["Invoices"].max_row == 1, "nothing may be written for a dead image"


# --- provenance honesty & the zero-items flag -------------------------------------------

def test_compare_failure_labels_the_survivor_honestly(monkeypatch, workdir):
    """Provenance regression (live run 2026-12-19, image (5)): when the
    compare turn fails while both branches stand, the written record is
    labelled with its actual source - never 'merged (merged)'."""
    patch_backends(monkeypatch, compare_raises=ConnectionError("gateway said no"))
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    rec = timing_line(target)
    assert rec["status"] == "merged (A)", rec
    wb = load_workbook(target)
    names = [wb["Items"].cell(row=r, column=3).value for r in (2, 3)]
    # survivor semantics, pinned: the coded item carries its search-resolved
    # name; the uncoded item keeps the agent's
    assert names[0] == "milk product", names
    assert names[1] == "Bread A", names


def test_zero_items_record_is_flagged_for_review(monkeypatch, workdir):
    """A record whose items came back empty still passes the identifiability
    guard on its headers; the review flag marks it instead of letting it pass
    silently (live-run finding: a zero-item invoice over a three-item
    receipt)."""
    patch_backends(monkeypatch, agent_empty=True)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    rec = timing_line(target)
    assert rec.get("zero_items_review") is True, rec
    assert rec["status"].startswith("merged"), rec
    wb = load_workbook(target)
    assert wb["Invoices"].max_row > 1, "headers are preserved, not skipped"


def test_survivor_prefers_the_richer_record(monkeypatch, workdir):
    """Finding-D regression (live run 2026-12-19, image (4)): when compare
    fails and one branch returned an empty item table while the sibling kept
    its items, the written record is the richer one - labelled with its
    actual source."""
    patch_backends(
        monkeypatch,
        compare_raises=ConnectionError("gateway said no"),
        empty_branch="a",
    )
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    rec = timing_line(target)
    assert rec["status"] == "merged (B)", rec
    wb = load_workbook(target)
    assert wb["Items"].cell(row=2, column=3).value == "Milk B"


# --- quality-mode gating ------------------------------------------------------------------

def test_mode_a_runs_only_the_deterministic_stages(monkeypatch, workdir):
    events = []
    patch_backends(monkeypatch, events=events)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1, "a")
    assert rc == 0
    labels = [label for label, _ in events]
    assert "fmt_start" in labels
    assert "collapse_start" not in labels and "compare_start" not in labels
    rec = timing_line(target)
    assert rec["status"].startswith("merged (A)"), rec
    wb = load_workbook(target)
    assert wb["Items"].max_row >= 3


def test_mode_b_runs_only_the_collapse_turn(monkeypatch, workdir):
    events = []
    patch_backends(monkeypatch, events=events)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1, "b")
    assert rc == 0
    labels = [label for label, _ in events]
    assert "collapse_start" in labels
    assert "fmt_start" not in labels and "compare_start" not in labels
    rec = timing_line(target)
    assert rec["status"].startswith("merged (B)"), rec
    wb = load_workbook(target)
    assert wb["Items"].cell(row=2, column=3).value == "Milk B"


def test_invalid_branch_mode_fails_fast():
    from pathlib import Path as _P

    rc = pipeline.run_batch(_P("nope"), _P("nope.xlsx"), 1, "x")
    assert rc == 2  # validation precedes any filesystem or model work


def test_env_quality_mode_fallback_and_trimming(monkeypatch, workdir):
    """Resolution order coverage: with the argument omitted the mode comes
    from BILL_OCR_BRANCHES, stripped and lowercased before validation."""
    monkeypatch.setenv("BILL_OCR_BRANCHES", " b ")
    events = []
    patch_backends(monkeypatch, events=events)
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    labels = [label for label, _ in events]
    assert "collapse_start" in labels
    assert "fmt_start" not in labels and "compare_start" not in labels


def test_survivor_count_semantics_richer_wins(monkeypatch, workdir):
    """Compare dead, both branches populated with DIFFERENT item counts:
    the richer count wins outright - item count outranks branch identity
    (README failure semantics), not mere non-emptiness."""
    patch_backends(
        monkeypatch,
        compare_raises=ConnectionError("gateway said no"),
        single_item_branch="a",
    )
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    rec = timing_line(target)
    assert rec["status"] == "merged (B)", rec  # A holds 1 item, B holds 2
    wb = load_workbook(target)
    rows = [r for r in wb["Items"].iter_rows(min_row=2, values_only=True) if r[0]]
    assert len(rows) == 2, rows


def test_survivor_both_empty_keeps_A_preference(monkeypatch, workdir):
    """Equal richness (zero items both sides) keeps the historical branch-A
    preference, and the zero-items review flag still fires."""
    patch_backends(
        monkeypatch,
        compare_raises=ConnectionError("gateway said no"),
        agent_empty=True,
    )
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1)
    assert rc == 0
    rec = timing_line(target)
    assert rec["status"] == "merged (A)", rec
    assert rec.get("zero_items_review") is True, rec


def test_skipped_status_blames_only_participating_branches(monkeypatch, workdir):
    """Quality-mode awareness in the skip diagnostic: in mode 'a' a dead
    format turn reports branch A alone - branch B never participated and
    must not be listed as having produced nothing."""
    patch_backends(monkeypatch, agent_raise_on="fmt")
    imgs, target = workdir
    rc = pipeline.run_batch(imgs, target, 1, "a")
    rec = timing_line(target)
    assert rec["status"].startswith("skipped"), rec
    assert "A:" in rec["status"] and "B:" not in rec["status"], rec


def test_oom_retirement_never_touches_endpoint_sentinels(monkeypatch):
    """Transport-blind retirement guard: a remote error whose text merely
    mentions memory/cuda must not permanently retire an endpoint-mode
    sentinel worker, while a local replica exhausting memory still retires."""
    import billocr.backends.ocr_items as oi_mod
    from types import SimpleNamespace

    async def boom(request, replica=None):
        raise RuntimeError("upstream 500: CUDA out of memory")

    monkeypatch.setattr(oi_mod, "ocr_items_request", boom)

    def ctx_with(reps):
        return SimpleNamespace(
            retired=set(), reps=reps, sem_ocr_items=asyncio.Semaphore(2)
        )

    sentinel_ctx = ctx_with([(None, None)])
    with pytest.raises(RuntimeError):
        asyncio.run(pipeline.decode_items(sentinel_ctx, Path("bill.jpg"), object(), 0))
    assert sentinel_ctx.retired == set(), "an endpoint sentinel must survive"

    local_ctx = ctx_with([(object(), object())])
    with pytest.raises(RuntimeError):
        asyncio.run(pipeline.decode_items(local_ctx, Path("bill.jpg"), object(), 0))
    assert local_ctx.retired == {0}, "a local OOM replica must retire"
