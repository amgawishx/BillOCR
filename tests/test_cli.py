"""CLI contract and import lightness: the guarantees of the published interface."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


# --- argparse front ------------------------------------------------------------------

def test_no_args_exits_2(monkeypatch):
    from billocr import cli

    monkeypatch.setattr(sys, "argv", ["billocr"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_help_lists_replicas(monkeypatch, capsys):
    from billocr import cli

    monkeypatch.setattr(sys, "argv", ["billocr", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "--replicas" in capsys.readouterr().out


# --- pipeline fail-fast (no model is ever loaded; every gate precedes model initialization) ---

def test_run_batch_missing_source_is_rc2(tmp_path):
    from billocr.pipeline import run_batch

    target = tmp_path / "t.xlsx"
    target.write_bytes(b"")
    assert run_batch(tmp_path / "nope", target, 1) == 2


def test_run_batch_empty_folder_is_rc2(tmp_path):
    from billocr.pipeline import run_batch

    empty = tmp_path / "imgs"
    empty.mkdir()
    target = tmp_path / "t.xlsx"
    target.write_bytes(b"")
    assert run_batch(empty, target, 1) == 2


def test_run_batch_missing_target_is_rc2(tmp_path):
    from billocr.pipeline import run_batch

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "x.png").write_bytes(b"")
    assert run_batch(imgs, tmp_path / "missing.xlsx", 1) == 2


# --- packaging metadata -------------------------------------------------------------------

@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib is stdlib from 3.11")
def test_console_script_declared():
    import tomllib  # standard library since 3.11; imported here so collection succeeds on Python 3.10

    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["billocr"] == "billocr.cli:main"
    assert data["project"]["name"] == "billocr"


# --- engine wiring ---------------------------------------------------------------------

def test_pipeline_backend_bindings_are_modules():
    """Import-shadowing guard: the engine reaches its backends through module
    aliases (agent/local_ocr/names/ocr_items). A top-level def of
    the same name would silently rebind them; this corresponds to an actual
    refactoring regression identified during the end-to-end dry run of
    2026-12-18."""
    import types

    from billocr import pipeline

    for name in ("agent", "local_ocr", "names", "ocr_items"):
        assert isinstance(getattr(pipeline, name), types.ModuleType), f"{name} is shadowed"


# --- import lightness (fresh interpreter; forbidden stacks remain unimported) --------------

def _light_env() -> dict:
    """A pristine subprocess environment: platform-appropriate system paths
    only, so the light-import check proves interpreter-level isolation on
    every CI runner."""
    import os

    env = {"PYTHONPATH": str(REPO / "src")}
    if os.name == "nt":
        env.update({"SYSTEMROOT": r"C:\Windows", "PATH": r"C:\Windows\system32"})
    else:
        env["PATH"] = os.defpath
    return env


def test_light_imports_pull_no_ml_stacks():
    code = (
        "import sys;"
        "import billocr, billocr.processing, billocr.prompts, billocr.xlsx,"
        " billocr.web_search, billocr.backends.dispatch;"
        "forbidden = [m for m in ('torch', 'transformers', 'cv2', 'camoufox', 'openai')"
        " if m in sys.modules];"
        "assert not forbidden, forbidden;"
        "print('light-ok')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_light_env(),
    )
    assert r.returncode == 0, r.stderr[-800:]
    assert "light-ok" in r.stdout