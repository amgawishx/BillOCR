"""BILL PIPELINE (the queue engine): processes a folder of bill images
through the full dual-branch + compare flow within a single process - the
models load once at startup and never reload. The CLI front end (argparse,
.env, logging) resides in cli.py.

The batch executes over a chain of asynchronous queues:

    loader -> input_q (a sliding window of images enforcing the memory cap;
    the loader refills it toward maximum capacity until the folder is
    exhausted; with image preprocessing enabled, each window-sized chunk is
    rectified through the CV chain first and the materialized copies are
    enqueued - originals on per-image failure) ->
    fanout (a duplication stage: every image is placed onto both OCR queues
    simultaneously) ->
        transcript_q (one worker - the configured transcript model
                      processes one request at a time, FIFO; local
                      checkpoint or endpoint per the BILL_OCR_MODEL
                      value shape) -> transcript_out (a
                      transcript reading)
        items_q    (one worker per replica - replicas decode in parallel;
                    a replica that exhausts its memory is retired for the
                    remainder of the run and its worker continues draining
                    the queue, failing fast) ->
                    items_out (a JSON per-line items string)

    The two output queues feed the branches through an early-start gate: an
    image's branch A begins as soon as its transcript arrives - the agent
    format turn overlaps any still-outstanding items decode, and the items
    JSON is awaited only where branch A consumes it (code attach / search
    tail). Branch B, the collapse turn (image plus both machine readings;
    the agent performs its own searches), begins once both readings are
    available. A single text-only agent compare/merge turn then produces
    the final record: the merged InvoiceResponse is appended to the target
    workbook; if the compare fails or only one branch survives, the
    richer survivor (by item count; branch A preferred among equally rich
    records) is appended unchanged instead - a valid single-branch result
    is never discarded. One timings line per image is
    written to <stem>_timings.jsonl beside the target as each image
    completes.

Deployment-specific values (endpoint URLs, model identifiers, keys) are
supplied by BILL_OCR_* environment variables - see README.md.

Usage: billocr <image|folder> <target.xlsx> [--replicas N] [--branches a|b|both]
    [--image-preprocess true|false] [--preprocess-workers N] [--no-flatten]
    [--diagnose DIR]
"""


from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from billocr.processing import (
    Handoff,
    agent_json_turn,
    apply_barcode_truth,
    apply_names,
    attach_codes,
    collapse_turn,
    compare_merge,
    image_request,
    search_resolve,
    text_request,
)
from billocr.backends import agent, local_ocr, names, ocr_items
from billocr.backends.barcodes import decode_barcodes
from billocr.prompts import FORMAT_PROMPT
from billocr.schemas.response_types import code_valid
from billocr.xlsx import append_invoices

LOGGER = logging.getLogger("main")

TRANSCRIPT_OCR_FAILED = "(transcript OCR failed - no reading)"
ITEMS_OCR_FAILED = "(items OCR failed - no reading)"
# the input window: never more than this many images in the pipeline at once
# (a hard memory cap) - the loader refills the queue toward it
INPUT_WINDOW = 10


class BatchContext:
    """Shared batch state: the sliding input window queue, one OCR queue per
    model (the fanout copies each image onto both), one output queue per
    model, the 3-request agent pool, the strictly-sequential transcript OCR
    lock, the concurrent items-decode cap, and the one-at-a-time search
    and xlsx locks. Items replicas are owned one per worker (a replica that
    exhausts its memory is retired and its worker continues draining,
    failing fast); there is no item-level cap - each stage queues on its
    own resource. When ``prep`` is set, the loader rectifies each
    window-sized chunk through the CV chain before admission."""

    def __init__(
        self,
        xlsx: Path,
        timings: Path,
        reps: list,
        branches: str = "both",
        prep: dict | None = None,
    ) -> None:
        self.xlsx, self.timings, self.reps = xlsx, timings, reps
        # image-preprocessing configuration for this run (None disables the
        # CV pass): work directory, configured extractor, worker count and
        # the materialized-output counter
        self.prep = prep
        # quality mode: which processing branches participate ('a', 'b', 'both')
        self.branches = branches
        self.sem_agent = asyncio.Semaphore(3)
        # strictly sequential: at most one transcript request in flight at
        # a time - FIFO, even while the model is busy
        self.sem_transcript = asyncio.Semaphore(1)
        self.sem_ocr_items = asyncio.Semaphore(2)
        self.search_lock = asyncio.Lock()
        self.xlsx_lock = asyncio.Lock()
        self.results: list[dict] = []
        self.retired: set[int] = set()
        # the pipeline queues
        self.input_q: asyncio.Queue = asyncio.Queue(maxsize=INPUT_WINDOW)
        self.transcript_q: asyncio.Queue = asyncio.Queue(maxsize=1)
        self.items_q: asyncio.Queue = asyncio.Queue(maxsize=max(len(reps), 1))
        self.transcript_out: asyncio.Queue = asyncio.Queue(maxsize=1)
        self.items_out: asyncio.Queue = asyncio.Queue(maxsize=max(len(reps), 1))
        self.branch_tasks: list[asyncio.Task] = []


def record_timing(ctx: BatchContext, rec: dict) -> None:
    """Synchronous append of a single line; the caller holds ctx.xlsx_lock
    (one writer per line, so the timings evidence file cannot contain torn
    or interleaved lines)."""
    with ctx.timings.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    ctx.results.append(rec)
    LOGGER.info(
        "%s: %s (e2e %.1fs, queue wait %.1fs)",
        rec["image"],
        rec.get("status", "?"),
        rec["e2e"],
        rec["queue"],
    )


async def ocr_transcript(ctx: BatchContext, image: Path, request) -> str:
    """The transcript reading: one attempt per image through the transcript
    model named by BILL_OCR_MODEL (local checkpoint or endpoint, decided by
    the value shape). Failures propagate to the caller, which records them
    for the affected image."""
    # one-shot attempt; transcript readings are never re-queued - a
    # request parked behind the sequential gate can outlive the run.
    async with ctx.sem_transcript:
        try:
            return await local_ocr.local_ocr_request(request)
        except Exception as e:
            LOGGER.warning("%s: transcript reading failed (%s)", image.name, type(e).__name__)
            raise


async def decode_items(ctx: BatchContext, image: Path, request, rid: int) -> str:
    """One items-OCR decode on this worker's own replica; a replica that
    exhausts its memory is retired for the remainder of the run (the worker
    continues draining the queue and fails promptly on its images rather
    than waiting out a pool timeout)."""
    if rid in ctx.retired:
        raise RuntimeError(f"items replica {rid} already retired")
    async with ctx.sem_ocr_items:  # memory guard: at most 2 replicas decode concurrently
        try:
            return await ocr_items.ocr_items_request(request, ctx.reps[rid])
        except Exception as e:
            sentinel = ctx.reps[rid][0] is None
            if not sentinel and (
                "memory" in str(e).lower() or "cuda" in type(e).__name__.lower()
            ):
                # retire the failed LOCAL replica: it is never used for
                # decoding again. Endpoint sentinels stand for request-level
                # concurrency, so a remote error text merely mentioning
                # memory/cuda must not permanently retire the worker.
                ctx.retired.add(rid)
                LOGGER.warning(
                    "%s: items replica %d retired on OOM; retired: %s",
                    image.name,
                    rid,
                    sorted(ctx.retired) or "none",
                )
            raise


async def _enqueue_image(ctx: BatchContext, image: Path) -> None:
    """One admission into the input window: the timing record opens here."""
    rec: dict = {"image": image.name, "t_queued": time.monotonic()}
    rec["t_start"] = time.monotonic()
    await ctx.input_q.put((image, image_request(image), rec))


async def preprocess_stage(chunk: list[Path], ctx: BatchContext) -> list[Path]:
    """Rectifies one window-sized chunk through the CV chain and
    materializes each result as a JPEG in the run's work directory.

    Degradation is per image: a failed extraction falls back to the original
    photo, and a stage-level failure returns the whole chunk unpreprocessed
    - the batch never sinks on CV trouble. Heavy imports stay function-local
    (the [local] extra supplies them); the dependency guard in run_batch
    normally rejects a missing stack before a run starts.
    """
    prep = ctx.prep
    if prep is None:  # the loader invokes this stage only under a configured run
        raise RuntimeError("preprocess_stage called without preprocessing configuration")
    try:
        import cv2  # lazy: [local] extra

        from billocr.preprocess.pipeline import preprocess_images

        results = await preprocess_images(
            chunk, workers=prep["workers"], extractor=prep["extractor"]
        )
    except Exception:
        LOGGER.exception(
            "preprocessing stage failed - feeding %d original photo(s)", len(chunk)
        )
        return list(chunk)
    paths: list[Path] = []
    for src, arr in zip(chunk, results):
        if arr is None:
            LOGGER.warning("%s: extraction failed - using the original photo", src.name)
            paths.append(src)
            continue
        prep["n"] += 1
        out = prep["dir"] / f"{src.stem}_{prep['n']:04d}_preprocessed.jpg"
        if cv2.imwrite(str(out), arr):
            paths.append(out)
        else:
            LOGGER.warning(
                "%s: could not write the preprocessed copy - using the original",
                src.name,
            )
            paths.append(src)
    return paths


async def loader(ctx: BatchContext, images: list) -> None:
    """The sliding window: maintains the input queue at capacity (up to the
    input-window cap, i.e., the memory cap) until the folder is exhausted;
    a slot frees as soon as the fanout removes the image, so the queue
    remains at maximum capacity throughout the run. With image preprocessing
    enabled (``ctx.prep`` set), each window-sized chunk is rectified before
    admission and the queue carries the materialized copies."""
    if ctx.prep is None:
        for p in images:
            await _enqueue_image(ctx, p)
    else:
        for start in range(0, len(images), INPUT_WINDOW):
            chunk = images[start : start + INPUT_WINDOW]
            t0 = time.monotonic()
            processed = await preprocess_stage(chunk, ctx)
            n_done = sum(
                1 for original, fed in zip(chunk, processed) if fed != original
            )
            LOGGER.info(
                "preprocessed %d/%d image(s) in %.1fs",
                n_done,
                len(chunk),
                time.monotonic() - t0,
            )
            for p in processed:
                await _enqueue_image(ctx, p)
    # awaited put: a full window still waiting for the fanout
    # would make put_nowait raise QueueFull
    await ctx.input_q.put(None)  # end of folder


async def fanout(ctx: BatchContext) -> None:
    """The duplication stage: every image removed from the input queue is
    placed onto both OCR queues (with more than one replica the items model
    can drain faster than the transcript OCR, so a single shared queue would
    couple the two lanes)."""
    while True:
        item = await ctx.input_q.get()
        if item is None:
            break
        item[2]["t_admitted"] = time.monotonic()  # sliding-window residency ends here
        await ctx.transcript_q.put(item)
        await ctx.items_q.put(item)
    # awaited puts: the queues may still hold non-sentinel items, so the
    # sentinels wait for the workers to free a slot instead of raising
    # QueueFull
    await ctx.transcript_q.put(None)  # end of run for the single transcript worker
    for _ in ctx.reps:  # one sentinel per items worker
        await ctx.items_q.put(None)


async def transcript_worker(ctx: BatchContext) -> None:
    """The single transcript consumer (limited to one concurrent request):
    each reading - success or exception - is placed on the transcript
    output queue."""
    while True:
        item = await ctx.transcript_q.get()
        if item is None:
            await ctx.transcript_out.put(None)  # forward the end marker
            break
        image, request, rec = item
        try:
            reading = await ocr_transcript(ctx, image, request)
        except Exception as e:
            reading = e
        await ctx.transcript_out.put((image, rec, reading))


async def items_worker(ctx: BatchContext, rid: int) -> None:
    """One worker per replica: consumes the items queue on its own replica.
    Memory exhaustion retires the replica; the worker continues draining
    (failing fast) so that the remaining images reach the surviving
    replicas without stalling."""
    while True:
        item = await ctx.items_q.get()
        if item is None:
            # forwards the end marker even when this worker received no
            # image (fewer images than replicas) - the feeder counts one
            # end marker per worker to determine when the stream is
            # complete
            await ctx.items_out.put(None)
            break
        image, request, rec = item
        try:
            reading = await decode_items(ctx, image, request, rid)
        except Exception as e:
            reading = e
        await ctx.items_out.put((image, rec, reading))


async def feeder(ctx: BatchContext) -> None:
    """Early-start input gate: branch A launches as soon as a transcript
    arrives (its format turn overlaps the still-running items decode); the
    items reading reaches it through a future that resolves - with the
    reading or its exception object, leaving the worker error model
    unchanged - when the items side arrives. An image whose items arrive
    first waits for the transcript, then launches with both values
    concrete. Branch B internally awaits the same items value, so it
    effectively still begins once both readings are available."""
    pending: dict = {}

    def launch(a_value, b_value, rec, image) -> None:
        ctx.branch_tasks.append(
            asyncio.create_task(run_branches(ctx, rec, image, a_value, b_value))
        )

    async def drain(out_q: asyncio.Queue, which: str, end_markers: int) -> None:
        seen = 0
        while True:
            item = await out_q.get()
            if item is None:
                seen += 1
                if seen == end_markers:
                    break
                continue
            image, rec, reading = item
            name = image.name
            side = pending.setdefault(name, {})
            side[which] = reading
            if "a" not in side or "b" not in side:
                # transcript-first: launch branch A now with a
                # pending-items future; the arriving items reading resolves
                # it (otherwise the drain below never fires and branch A
                # fails fast on an unavailable transcript, exactly as the
                # former both-ready gate did).
                if "a" in side and not side.get("spawned"):
                    fut = asyncio.get_running_loop().create_future()
                    side["items_fut"] = fut
                    side["spawned"] = True
                    launch(side["a"], fut, rec, image)
                continue
            # both readings available (success or failure objects alike)
            rec["ocr"] = round(time.monotonic() - rec["t_start"], 1)
            LOGGER.info("%s: OCR in %.1fs", image.name, rec["ocr"])
            if side.get("spawned"):
                fut = side.pop("items_fut")
                pending.pop(name, None)
                if not fut.done():
                    fut.set_result(reading)
            else:
                # items arrived first: both readings are concrete now, and
                # b_value is the stored ITEMS reading - never the transcript
                # that triggered this launch
                pending.pop(name, None)
                launch(side["a"], side["b"], rec, image)

    await asyncio.gather(
        drain(ctx.transcript_out, "a", 1),
        drain(ctx.items_out, "b", len(ctx.reps)),
    )


async def run_branches(
    ctx: BatchContext,
    rec: dict,
    image: Path,
    transcript_result,
    items_result,
) -> None:
    """Runs one image's branches -> compare/merge (the survivor when the
    compare fails) -> xlsx append and one timings line. Never raises:
    per-stage failures are recorded in the rec dict and become the status
    line. items_result may be a Future (early-start launch upon transcript
    arrival): awaiting it yields the items reading or its exception object;
    futures may be awaited more than once, so both branches share it safely.
    Note: rec["a"] is branch A's total wall time - when branch A completes
    before the items decode, it includes the wait for that future (rec["b"]
    still measures the collapse turn alone, with branch B awaiting the items
    value before its clock). The quality mode gates participation: 'a' runs
    branch A only, 'b' branch B only, 'both' (the default) both plus the
    compare/merge adjudication."""
    transcript_ok = not isinstance(transcript_result, BaseException)
    transcript_text = transcript_result if transcript_ok else None

    async def items_reading():
        if isinstance(items_result, asyncio.Future):
            return await items_result
        return items_result

    try:
        # --- branch A (deterministic stages) - requires the transcript
        # immediately; requires the items reading only where it is
        # consumed
        async def branch_a():
            """Branch A - the deterministic stages: agent format turn, web
            search, name resolution, code attachment, name application.
            Requires the transcript reading; the items JSON is awaited during
            execution."""
            if not transcript_ok:
                raise transcript_result
            t0 = time.monotonic()
            try:
                async def _format_call():
                    async with ctx.sem_agent:
                        return await agent.agent_request(
                            text_request(FORMAT_PROMPT + transcript_text)
                        )

                resp = await agent_json_turn(_format_call, f"{image.name}: format turn")
                handoff = Handoff()
                handoff.put(resp)  # pre-filled: search_resolve's wait() returns immediately
                reading = await items_reading()  # the overlap point: already-resolved futures return immediately
                items_ok = not isinstance(reading, BaseException)
                items_json = reading if items_ok else None
                items = json.loads(items_json) if items_ok else []
                codes = list(
                    dict.fromkeys(
                        it["code"]
                        for it in items
                        if it.get("code") and code_valid(it["code"])
                    )
                )
                names: dict = {}
                if codes:
                    async with ctx.search_lock:
                        names = await search_resolve(codes, handoff)
                attach_codes(resp, items)
                apply_names(resp, names)
                missing = list(
                    dict.fromkeys(
                        it.code for it in resp.items if it.code and it.code not in names
                    )
                )
                if missing:  # codes identified by the agent that the items reader did not encounter
                    async with ctx.search_lock:
                        apply_names(resp, await search_resolve(missing, handoff))
            finally:
                rec["a"] = round(time.monotonic() - t0, 1)
            return resp

        # --- branch B (collapse turn) - reads the image plus both machine
        # readings, so it awaits the items value before its own clock starts
        # (effectively the former both-ready gate, without the queueing lag)
        async def branch_b():
            """Branch B - the collapse turn (image plus both readings; the
            agent performs its own searches). Requires at least one
            reading."""
            reading = await items_reading()
            items_ok = not isinstance(reading, BaseException)
            if not (transcript_ok or items_ok):
                raise RuntimeError("both OCRs failed")
            n_txt = transcript_text if transcript_ok else TRANSCRIPT_OCR_FAILED
            h_txt = reading if items_ok else ITEMS_OCR_FAILED
            t0 = time.monotonic()
            try:
                async with ctx.sem_agent:
                    resp = await collapse_turn(image, n_txt, h_txt)
            finally:
                rec["b"] = round(time.monotonic() - t0, 1)
            return resp

        # Quality-mode gating: unselected branches simply do not participate;
        # every downstream path already handles an absent branch result.
        runners = []
        if ctx.branches in ("a", "both"):
            runners.append(("a", branch_a))
        if ctx.branches in ("b", "both"):
            runners.append(("b", branch_b))
        gathered = await asyncio.gather(
            *(fn() for _, fn in runners), return_exceptions=True
        )
        resp_a = resp_b = None
        for (tag, _runner), res in zip(runners, gathered):
            if not isinstance(res, BaseException):
                if tag == "a":
                    resp_a = res
                else:
                    resp_b = res
            else:
                rec[f"{tag}_error"] = f"{type(res).__name__}: {res}"
                LOGGER.error(
                    "%s: branch %s failed: %s", image.name, tag.upper(), res
                )

        # --- compare/merge. The merge requires both results; a failed
        # compare or a single failed branch falls back to the richest
        # survivor (branch A preferred among equally rich records), so a
        # lone valid response is never silently discarded.
        merged = None
        src = None  # how the record was produced; assigned once, below
        if resp_a is not None and resp_b is not None:
            t0 = time.monotonic()
            try:
                async with ctx.sem_agent:
                    merged = await compare_merge(resp_a, resp_b)
                    src = "merged"
            except Exception as e:
                LOGGER.error(
                    "%s: compare failed: %s - using a single branch", image.name, e
                )
            rec["compare"] = round(time.monotonic() - t0, 1)
        if src is None and (resp_a is not None or resp_b is not None):
            # Survivor selection prefers the RICHER record by item COUNT: an
            # emptied item table loses to a populated sibling regardless of
            # branch (live-run finding D, image (4), 2026-12-19); among
            # equally rich records branch A keeps the historical preference.
            # The label always reports the source that supplied the record.
            candidates = [
                (r, tag)
                for r, tag in ((resp_a, "A"), (resp_b, "B"))
                if r is not None
            ]
            merged, src = max(
                candidates, key=lambda c: (len(c[0].items), c[1] == "A")
            )
        if merged is not None:
            # Orthogonal third vote: pixel-decoded barcodes repair garbled
            # textual codes before the record is written. Repair-only
            # semantics (apply_barcode_truth): never injects a code and
            # never demotes a valid reading; scan failure leaves the
            # textual codes untouched.
            try:
                decoded = await asyncio.to_thread(decode_barcodes, image)
                if decoded:
                    rec["decoded_barcodes"] = len(decoded)
                    rec["barcode_fixes"] = apply_barcode_truth(merged, decoded)
            except Exception as e:
                LOGGER.warning(
                    "%s: barcode scan unavailable (%s); textual codes stand",
                    image.name,
                    type(e).__name__,
                )
            t0 = time.monotonic()
            async with ctx.xlsx_lock:
                ids = await asyncio.to_thread(append_invoices, ctx.xlsx, [merged])
            rec["xlsx"] = round(time.monotonic() - t0, 2)
            rec["invoice"] = ids[0] if ids else None
            rec["items"] = len(merged.items)
            rec["codes"] = sum(1 for it in merged.items if it.code)
            if ids and not merged.items:
                # Headers alone passed the identifiability guard, yet the
                # document almost certainly carries items (live-run finding:
                # a zero-item invoice was written over a three-item receipt).
                # Flag for review rather than pass it off silently.
                rec["zero_items_review"] = True
                if src == "merged":
                    origin = ""
                elif ctx.branches == "both":
                    origin = " (single-branch survivor)"
                else:
                    origin = f" (quality mode '{ctx.branches}')"
                LOGGER.warning(
                    "%s: invoice %s written with ZERO items%s - review against the source",
                    image.name,
                    rec["invoice"],
                    origin,
                )
            # An unidentifiable result (all-None headers, no items) is skipped
            # by append_invoices; it is reported as not written rather than as
            # merged.
            rec["status"] = (
                f"merged ({src})"
                if ids
                else "skipped - unidentifiable (no date/issuer, no items)"
            )
            LOGGER.info(
                "%s: %s %s (%d items, %d codes): a %.1fs, b %.1fs, compare %ss",
                image.name,
                rec["status"],
                rec["invoice"],
                rec["items"],
                rec["codes"],
                rec.get("a", 0),
                rec.get("b", 0),
                rec.get("compare", 0),
            )
        else:
            why = []
            if resp_a is None and ctx.branches in ("a", "both"):
                why.append("A: " + rec.get("a_error", "no result"))
            if resp_b is None and ctx.branches in ("b", "both"):
                why.append("B: " + rec.get("b_error", "no result"))
            rec["status"] = "skipped - " + "; ".join(why)
            LOGGER.error("%s: %s", image.name, rec["status"])
    except Exception as e:
        rec["status"] = f"crashed - {type(e).__name__}: {e}"
        LOGGER.exception("%s: crashed", image.name)
    finally:
        rec["queue"] = round(rec.get("t_admitted", rec["t_start"]) - rec["t_queued"], 1)
        rec["e2e"] = round(time.monotonic() - rec["t_start"], 1)
        rec.setdefault("status", "crashed")
        async with ctx.xlsx_lock:
            record_timing(ctx, rec)


def vram_free_mb() -> float | None:
    """Returns free GPU memory in MB (nvidia-smi); None when it cannot be
    read."""
    import subprocess

    try:
        out = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            .stdout.strip()
            .splitlines()
        )
        return float(out[0]) if out else None
    except Exception:
        return None


async def run_all(ctx: BatchContext, images: list) -> None:
    """Drives the queue pipeline: the loader fills the sliding input window,
    the fanout places each image onto both OCR queues, the workers produce
    the two output queues, and the feeder launches each image's branches as
    their readings become available. The branch tasks themselves are
    gathered last."""
    tasks = [
        asyncio.create_task(loader(ctx, images)),
        asyncio.create_task(fanout(ctx)),
        asyncio.create_task(transcript_worker(ctx)),
        *(asyncio.create_task(items_worker(ctx, i)) for i in range(len(ctx.reps))),
        asyncio.create_task(feeder(ctx)),
    ]
    await asyncio.gather(*tasks)
    await asyncio.gather(*ctx.branch_tasks)


def run_batch(
    src: Path,
    xlsx: Path,
    replicas_n: int,
    branches: str | None = None,
    image_preprocess: str | bool | None = None,
    preprocess_workers: int = 1,
    no_flatten: bool = False,
    diagnose_dir: Path | None = None,
) -> int:
    """Runs one batch end to end: fails fast on an invalid quality mode,
    preprocessing setting, or source/target path, loads the models once,
    drives the queue pipeline, prints the summary table, and returns the
    process exit code. cli.py owns argument parsing, .env loading, and
    logging setup."""
    # Quality mode: the explicit argument wins, then BILL_OCR_BRANCHES, then
    # the architectural default - the full dual-reading cross-validation.
    if branches is None:
        branches = os.environ.get("BILL_OCR_BRANCHES", "both")
    branches = branches.strip().lower()
    if branches not in ("a", "b", "both"):
        LOGGER.error("invalid branch mode %r: expected 'a', 'b' or 'both'", branches)
        return 2
    # Image preprocessing: the explicit argument wins, then
    # BILL_OCR_IMAGE_PREPROCESS, then the default - the original photos feed
    # the OCR lanes unchanged.
    if image_preprocess is None:
        image_preprocess = os.environ.get("BILL_OCR_IMAGE_PREPROCESS", "false")
    image_preprocess = str(image_preprocess).strip().lower()
    if image_preprocess not in ("true", "false"):
        LOGGER.error(
            "invalid image-preprocessing setting %r: expected 'true' or 'false'",
            image_preprocess,
        )
        return 2
    if not src.exists():
        LOGGER.error("source does not exist: %s", src)
        return 2
    try:
        images = sorted(src.iterdir()) if src.is_dir() else [src]
    except OSError as e:
        LOGGER.error("cannot read source %s: %s", src, e)
        return 2
    exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"}
    images = [p for p in images if p.suffix.lower() in exts]
    if not images:
        LOGGER.error("no images in %s", src)
        return 2
    if not xlsx.is_file():
        # fails fast on an invalid target path at startup instead of
        # failing every image at the first xlsx append
        LOGGER.error("target xlsx does not exist: %r (pass a native C:/... path)", xlsx)
        return 2
    # Every input gate has passed: construct the preprocessing work directory
    # HERE, so a run rejected above can never strand a temp dir (removal lives
    # in the finally around run_all below).
    prep: dict | None = None
    if image_preprocess == "true":
        missing = [
            m for m in ("cv2", "torch") if importlib.util.find_spec(m) is None
        ]
        if missing:
            LOGGER.error(
                "image preprocessing requested but %s is not installed - "
                'install the local extra: pip install "billocr[local]"',
                " and ".join(missing),
            )
            return 2
        if diagnose_dir is not None:
            diagnose_dir.mkdir(parents=True, exist_ok=True)
        from billocr.preprocess.pipeline import BillExtractor  # lazy: [local] extra

        prep = {
            "dir": Path(tempfile.mkdtemp(prefix="billocr-prep-")),
            "extractor": BillExtractor(
                diagnose_dir=diagnose_dir, flatten=not no_flatten
            ),
            "workers": max(1, int(preprocess_workers)),
            "n": 0,
        }
        LOGGER.info(
            "image preprocessing ON: %d worker(s), flatten=%s, diagnose=%s",
            prep["workers"],
            not no_flatten,
            diagnose_dir or "-",
        )
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    timings = xlsx.with_name(xlsx.stem + "_timings.jsonl")
    if timings.exists():
        timings.unlink()  # a new target implies a new timing log
    LOGGER.info(
        "batch: %d images (input window %d, then stage-queue on the resource "
        "pools), branches=%s, %d items replicas, target %s",
        len(images),
        INPUT_WINDOW,
        branches,
        replicas_n,
        xlsx,
    )

    free_before = vram_free_mb()
    t0 = time.monotonic()
    agent.load_agent()  # fails fast on a missing BILL_OCR_AGENT_KEY
    names.load_names()  # preloaded: branch A's per-code name aggregation
    reps = ocr_items.load_ocr_items_replicas(replicas_n)
    load_s = time.monotonic() - t0
    if not reps:
        LOGGER.error("no items replica loaded")
        return 1
    free_after = vram_free_mb()
    LOGGER.info(
        "models loaded in %.1fs (%d of %d requested items replica(s)); VRAM free MB %s -> %s",
        load_s,
        len(reps),
        replicas_n,
        int(free_before) if free_before is not None else "?",
        int(free_after) if free_after is not None else "?",
    )
    if free_after is not None and free_after < 1024:
        LOGGER.warning(
            "under 1 GB VRAM left - OOM risk while OCR overlaps agent turns"
        )

    ctx = BatchContext(xlsx, timings, reps, branches, prep)

    t_wall = time.monotonic()
    try:
        asyncio.run(run_all(ctx, images))
    finally:
        # the running gateway terminates each in-flight turn when its TCP
        # connection closes; the open connections are closed here so that a
        # batch exit cannot orphan turns
        agent.agent_shutdown()
        if prep is not None:
            # the rectified copies were consumed by the run; the work
            # directory never outlives the batch
            shutil.rmtree(prep["dir"], ignore_errors=True)
    merged_n = sum(
        1 for r in ctx.results if str(r.get("status", "")).startswith("merged")
    )
    LOGGER.info(
        "BATCH done in %.1fs (%d images, %d merged, %d not merged)",
        time.monotonic() - t_wall,
        len(images),
        merged_n,
        len(ctx.results) - merged_n,
    )

    print("\n=== batch summary (s) ===")
    print(
        f"  {'image':42s} {'status':24s} {'e2e':>7s} {'queue':>6s} {'ocr':>7s} "
        f"{'a':>7s} {'b':>7s} {'cmp':>6s}"
    )
    for r in ctx.results:
        print(
            f"  {r['image'][:42]:42s} {str(r.get('status', '?'))[:24]:24s} "
            f"{r.get('e2e', 0):7.1f} {r.get('queue', 0):6.1f} {r.get('ocr', 0):7.1f} "
            f"{r.get('a', 0):7.1f} {r.get('b', 0):7.1f} {r.get('compare', 0):6.1f}"
        )
    return 0

