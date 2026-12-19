"""Image-preprocessing integration: setting resolution and precedence, the
dependency guard, the loader swap (window-chunked rectification before
admission), and the per-image / stage-level failure fallbacks.

Fully offline: the CV stack is never imported - the heavy modules are faked
through sys.modules injection (the established pattern of
tests/test_endpoint_slots.py), and the engine-level tests drive the queue
machinery directly with phantom image paths."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import billocr
from billocr import pipeline


def _ctx(tmp_path: Path, **overrides) -> pipeline.BatchContext:
    """A BatchContext with placeholder state; only ``prep`` matters here."""
    fields = {
        "xlsx": tmp_path / "t.xlsx",
        "timings": tmp_path / "tim.jsonl",
        "reps": [None],
        "branches": "both",
        "prep": None,
    }
    fields.update(overrides)
    return pipeline.BatchContext(**fields)


def _drive_loader(ctx: pipeline.BatchContext, imgs: list) -> list:
    """Runs the loader with a concurrent drainer and returns the admitted
    items in order: the sliding window only flows while a consumer removes
    items (the production drainer is the fanout), so the test must play that
    role - exactly how run_all schedules the loader and the fanout together."""

    async def drive() -> list:
        loader_task = asyncio.create_task(pipeline.loader(ctx, imgs))
        items = []
        while True:
            item = await ctx.input_q.get()
            if item is None:
                break
            items.append(item)
        await loader_task
        return items

    return asyncio.run(drive())


# --- setting resolution, precedence and the dependency guard ------------------

def test_invalid_preprocess_setting_is_rc2(tmp_path, monkeypatch, caplog):
    from billocr.pipeline import run_batch

    monkeypatch.delenv("BILL_OCR_IMAGE_PREPROCESS", raising=False)
    target = tmp_path / "t.xlsx"
    target.write_bytes(b"")
    assert run_batch(tmp_path / "imgs", target, 1, image_preprocess="maybe") == 2
    assert "expected 'true' or 'false'" in caplog.text


def test_env_setting_honored_and_guard_fires(tmp_path, monkeypatch, caplog):
    """Env-enablement reaches the dependency guard: with valid source and
    target fixtures but the CV stack hidden, the run fails on the missing
    stack naming the local extra - proving BILL_OCR_IMAGE_PREPROCESS was
    parsed and acted upon."""
    from billocr.pipeline import run_batch

    monkeypatch.setenv("BILL_OCR_IMAGE_PREPROCESS", "true")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name in ("cv2", "torch") else real_find_spec(name),
    )
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "x.png").write_bytes(b"")
    target = tmp_path / "t.xlsx"
    target.write_bytes(b"")
    assert run_batch(imgs, target, 1) == 2
    assert "billocr[local]" in caplog.text


def test_explicit_flag_beats_env(monkeypatch, tmp_path, caplog):
    """The explicit argument wins over the environment, exactly like
    --branches: env says false, the flag says true, and the guard firing
    (rather than the run proceeding past validation) proves the flag's
    value prevailed."""
    from billocr.pipeline import run_batch

    monkeypatch.setenv("BILL_OCR_IMAGE_PREPROCESS", "false")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name in ("cv2", "torch") else real_find_spec(name),
    )
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "x.png").write_bytes(b"")
    target = tmp_path / "t.xlsx"
    target.write_bytes(b"")
    assert run_batch(imgs, target, 1, image_preprocess="true") == 2
    assert "billocr[local]" in caplog.text


# --- loader swap ----------------------------------------------------------------

def test_loader_without_prep_feeds_originals(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("preprocess_stage must not run when prep is unset")

    monkeypatch.setattr(pipeline, "preprocess_stage", explode)
    ctx = _ctx(tmp_path)
    imgs = [tmp_path / n for n in ("a.png", "b.jpg", "c.webp")]
    items = _drive_loader(ctx, imgs)
    assert [item[0] for item in items] == imgs
    assert [item[2]["image"] for item in items] == ["a.png", "b.jpg", "c.webp"]
    # the inverse pin: without preprocessing the requests carry the originals
    assert [item[1].content[0].image for item in items] == [str(p) for p in imgs]


def test_loader_with_prep_enqueues_window_chunked_copies(tmp_path, monkeypatch):
    seen_chunks: list[int] = []
    work = tmp_path / "work"
    work.mkdir()

    async def fake_stage(chunk, ctx_):
        seen_chunks.append(len(chunk))
        return [work / f"prep_{len(seen_chunks)}_{i}.jpg" for i in range(len(chunk))]

    monkeypatch.setattr(pipeline, "preprocess_stage", fake_stage)
    ctx = _ctx(
        tmp_path,
        prep={"dir": work, "extractor": object(), "workers": 1, "n": 0},
    )
    # 12 images exercise the window chunking: INPUT_WINDOW-sized batches
    imgs = [tmp_path / f"img_{i:02d}.png" for i in range(12)]
    items = _drive_loader(ctx, imgs)
    assert seen_chunks == [pipeline.INPUT_WINDOW, len(imgs) - pipeline.INPUT_WINDOW]
    assert len(items) == len(imgs)
    assert all(item[0].parent == work for item in items)
    # the timing record names the materialized copy, not the original
    assert items[0][2]["image"].startswith("prep_1_")
    # payload-capture pin: the request every backend receives carries the
    # PREPROCESSED path - and never an original (guards against wiring that
    # processes the photos but still feeds the originals downstream)
    req_paths = [item[1].content[0].image for item in items]
    assert req_paths == [str(item[0]) for item in items]
    assert not set(req_paths) & {str(p) for p in imgs}


# --- preprocess_stage fallbacks (faked CV stack via sys.modules) ----------------

def _fake_cv_stack(monkeypatch, results_fn):
    """Installs fake cv2 and billocr.preprocess.pipeline modules; returns the
    recorded imwrite calls."""
    written: dict[str, object] = {}

    fake_cv2 = types.ModuleType("cv2")

    def fake_imwrite(path, arr):
        written[path] = arr
        return True

    fake_cv2.imwrite = fake_imwrite
    fake_pkg = types.ModuleType("billocr.preprocess")
    fake_pkg.__path__ = []  # package marker: submodule resolution stops here
    fake_pp = types.ModuleType("billocr.preprocess.pipeline")
    fake_pp.preprocess_images = results_fn
    monkeypatch.setitem(sys.modules, "billocr.preprocess", fake_pkg)
    monkeypatch.setitem(sys.modules, "billocr.preprocess.pipeline", fake_pp)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(billocr, "preprocess", fake_pkg, raising=False)
    return written


def test_stage_materializes_and_falls_back_per_image(tmp_path, monkeypatch, caplog):
    async def fake_preprocess_images(images, workers=1, extractor=None):
        assert workers == 2 and extractor is not None
        return [object(), None]  # second extraction fails

    written = _fake_cv_stack(monkeypatch, fake_preprocess_images)
    ctx = _ctx(
        tmp_path,
        prep={"dir": tmp_path, "extractor": object(), "workers": 2, "n": 7},
    )
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    out = asyncio.run(pipeline.preprocess_stage([a, b], ctx))
    # the successful extraction was materialized under the run counter;
    # the failed one fell back to its original photo
    assert out[0].name == "a_0008_preprocessed.jpg"
    assert out[1] == b
    assert list(written) == [str(out[0])]
    assert "using the original photo" in caplog.text


def test_stage_returns_chunk_on_stage_level_failure(tmp_path, monkeypatch, caplog):
    async def broken(images, workers=1, extractor=None):
        raise RuntimeError("extractor exploded")

    _fake_cv_stack(monkeypatch, broken)
    ctx = _ctx(
        tmp_path,
        prep={"dir": tmp_path, "extractor": object(), "workers": 1, "n": 0},
    )
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    out = asyncio.run(pipeline.preprocess_stage([a, b], ctx))
    assert out == [a, b]  # the whole chunk degrades to originals, never raises
    assert "feeding 2 original photo(s)" in caplog.text


def test_failed_run_leaves_no_prep_workdir(tmp_path):
    """Prep construction sits behind every input gate: a run rejected on the
    source/target paths must not strand a temp work directory (an early
    return skips the finally-attached cleanup otherwise)."""
    import glob
    import tempfile

    from billocr.pipeline import run_batch

    pattern = tempfile.gettempdir() + "/billocr-prep-*"
    before = set(glob.glob(pattern))
    rc = run_batch(tmp_path / "nope", tmp_path / "t.xlsx", 1, image_preprocess="true")
    after = set(glob.glob(pattern))
    assert rc == 2
    assert after <= before, f"leaked prep dirs: {sorted(after - before)}"