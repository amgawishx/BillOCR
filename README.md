<p align="center">
  <img src="https://raw.githubusercontent.com/amgawishx/BillOCR/master/docs/BillOCR.svg" alt="BillOCR logo" width="520">
</p>

# BillOCR

![CI](https://github.com/amgawishx/BillOCR/actions/workflows/ci.yml/badge.svg) [![PyPI version](https://img.shields.io/pypi/v/billocr.svg?cacheSeconds=21600)](https://pypi.org/project/billocr/) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/amgawishx/BillOCR/blob/master/LICENSE) ![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.14-blue.svg)

## Contents

- [Motivation and scope](#motivation-and-scope)
- [Installation](#installation)
- [Usage](#usage)
  - [Quick start](#quick-start)
  - [Batch run (CLI)](#batch-run-cli)
  - [Quality modes](#quality-modes)
  - [Library](#library)
  - [Image preprocessing (optional)](#image-preprocessing-optional)
    - [How the rectification works](#how-the-rectification-works)
- [Architecture](#architecture)
  - [Failure semantics](#failure-semantics)
- [Data contract](#data-contract)
- [Layout](#layout)
- [Configuration](#configuration)
- [Extending](#extending)
- [Dependencies](#dependencies)
- [Logging](#logging)
- [Development](#development)
- [License](#license)
- [AI Usage Disclaimer](#ai-usage-disclaimer)

BillOCR is a batch pipeline that converts photographed bills, invoices, and
receipts into structured records within an Excel workbook. Every document
image passes through two independent OCR readings, two parallel processing
branches, and one text-only compare/merge step, designed so that a single
erroneous reading need not invalidate an invoice record. The design targets
the best quality a deployment's resources can support: a machine limited to
hosted-model API access (no GPU) runs the same pipeline against endpoints,
with no torch involved, and any configuration in between is reached through
per-slot backend selection. Each model slot binds to a local checkpoint or an
OpenAI-compatible endpoint via environment variables
([Configuration](#configuration)); the dual-reading ensemble itself is
selectable per deployment ([Quality modes](#quality-modes)); and the output
format is a general-purpose schema intended for per-deployment adaptation
([Data contract](#data-contract)).

## Motivation and scope

**Design rationale.** BillOCR applies multi-reader ensembling with rule-based
referees and model-adjudicated reconciliation, targeting settings in which
individual readers cannot be relied upon: small, locally hosted models
transcribing non-standard documents. Two independent OCR readings feed two
parallel processing branches; a single text-only agent turn performs the
compare/merge adjudication. Rule-based checks (EAN-13 check-digit arbitration,
cross-branch code/name pairing, invalid-name filters) resolve cases that
statistical agreement cannot, and every stage degrades gracefully — a failed
branch yields to its surviving result, an unreadable image is skipped rather
than filled with guessed values. Redundancy is justified by measured failure
behavior: weak readers make errors that are correlated but not identical. In
paired validation runs on real receipts, duplicate readings diverged on item
counts, prices, and code digits, while the ensemble preserved the invoice
records despite individual branch failures. Pixel-level barcode decoding
supplies an orthogonal signal: camera-read barcodes have largely independent
failure modes from the text models, and decoded identifiers repair garbled
codes under strictly conservative rules.

**Target environments.** Self-hosted and air-gapped deployments, modest GPU
budgets, privacy-bound batches, hosted frontier-model API access without
local accelerators, and documents in non-standard or low-resource scripts. The
system was designed and validated on Arabic retail and pharmacy receipts
containing Western digits (0–9) mixed with Arabic-Indic digits, captured by
mobile phone rather than flatbed scanner. Slots bind per deployment — locally
hosted weights in-process, OpenAI-compatible endpoints, or a mix across
slots. The three model slots are transport-agnostic; the agent slot
additionally requires a server implementing the session and disconnect
semantics documented under [Configuration](#configuration). Privacy-bound
batches imply fully local slots: an endpoint-valued slot transmits document
images to the configured service.

**Applicability boundaries.**

- *Clean, standard-language documents* (English/Latin scripts, digitally
  generated or flatbed-scanned) do not require this apparatus: a single modern
  vision-language call with structured output, or conventional OCR plus a
  parser, suffices at substantially lower computational cost. The additional
  ensemble cost is warranted only where individual readings prove unreliable.
- *Organizations with enterprise AI access* (hosted frontier models, reliable
  rate limits) may replace most of the pipeline with a single strong model
  call; the residual value of this package lies in batch orchestration,
  workbook integration, offline operation, and the degradation guarantees
  stated above.
- *Latency-sensitive or interactive use* is out of scope: BillOCR is a
  throughput-oriented batch pipeline whose per-image cost deliberately includes
  redundancy (minutes per image on consumer hardware).

**Advantages.**

- Per-slot backend selection spanning fully local, mixed, and fully hosted deployments
- A quality mechanism validated on irregular real-world receipts
- Graceful degradation at every boundary (fallback, salvage, skip-rather-than-corrupt writes)
- Orthogonal barcode evidence for identifier repair
- Excel-native output with anti-overwrite slot protection

**Limitations.**

- A GPU is strongly recommended (CPU execution completes runs, but slowly)
- Per-image latency is on the order of minutes by design
- Prompt defaults reflect Arabic-market conventions (the schema itself is domain-neutral — prompts and models are adapted per deployment)
- The workbook writer expects a specific Invoices/Items table pattern
- Performance limits inherent to small models are a real constraint, with documented upgrade paths via a domain-fine-tuned reader or a stronger configured endpoint
- Barcode scanning is best-effort, with measured engine behavior documented in `billocr/backends/barcodes.py`
- Web-search name resolution requires internet access and a one-time browser-binary fetch; offline runs degrade to the agent's own name candidates (see [Failure semantics](#failure-semantics))

## Installation

Python 3.10+ for the core, `[endpoints]` and `[web]` extras; the `[local]`
stack's tested transformers release (5.x) requires Python 3.11+, so
local-model deployments should run 3.11 or newer. The offline CI suite runs
on 3.10 without ML stacks; the full matrix is 3.10 / 3.12 / 3.14. The heavy
model stacks are optional extras; install only what a deployment uses:

```bash
pip install billocr                        # core: schemas + xlsx writer
pip install "billocr[endpoints]"           # + OpenAI-compatible endpoints (agent slot; URL-valued model slots)
pip install "billocr[local]"               # + in-process models (torch/transformers stack)
pip install "billocr[web]"                 # + identifier lookup (camoufox/playwright)
pip install "billocr[all]"                 # everything (+ python-dotenv .env loading)
```

The latest development snapshot installs straight from the repository:
`pip install "billocr[all] @ git+https://github.com/amgawishx/BillOCR.git"`.

Deployment patterns: a hosted-model-only machine needs `[endpoints]` (plus
`[web]`/`[all]` as required) and sets every slot variable to an endpoint URL —
no GPU and no torch involved. A fully local machine installs `[local]` and
points slots at checkpoints. Mixed configurations are first-class: any subset
of slots may be local.

A hosted-only deployment configures the slots as base URLs (the OpenAI client
appends the completions path); authenticate the shared slot policy and the
agent slot with `BILL_OCR_ENDPOINT_KEY` and `BILL_OCR_AGENT_KEY`:

```text
BILL_OCR_MODEL=https://slot-a.example/v1
BILL_OCR_ITEMS_MODEL=https://slot-b.example/v1
BILL_OCR_NAMES_MODEL=https://slot-c.example/v1
BILL_OCR_ENDPOINT_MODEL=model-name-required-by-your-endpoint
BILL_OCR_AGENT_URL=http://agent-host:8642/v1
BILL_OCR_AGENT_MODEL=agent-model-name
```

The agent gateway must implement the session/disconnect contract described
under [Configuration](#configuration); a generic OpenAI-compatible API does
not reproduce the watchdog semantics. Identifier lookup (`[web]`) provisions
the Camoucat browser build on first use — a one-time download
(`python -m camoufox fetch` pre-provisions it explicitly); air-gapped machines
should pre-provision the browser or accept the degraded name resolution
described under [Failure semantics](#failure-semantics).

For development from a checkout:

```bash
git clone https://github.com/amgawishx/BillOCR.git
cd BillOCR
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[all,dev]"
```

Importing `billocr` remains lightweight (no ML stacks at import time); each
backend loads its models lazily on first use.

## Usage

### Quick start

Four commands from a fresh checkout (details in the sections below):

```bash
pip install -e ".[all]"                       # or the channel variants under Installation
cp .env.example .env                          # then fill in slots, agent gateway and keys
python -c "from billocr.xlsx import create_template; create_template('invoices.xlsx')"
billocr photos/ invoices.xlsx                 # records append to the workbook
```

### Batch run (CLI)

The `billocr` console script executes the queue pipeline over a folder of
images into an existing target workbook:

```bash
cp .env.example .env         # then fill in endpoints, models and keys
# Windows (cmd): copy .env.example .env
python -c "from billocr.xlsx import create_template; create_template('invoices.xlsx')"
billocr <image|folder> invoices.xlsx [--replicas N] [--branches a|b|both]
```

- The target workbook (above, `invoices.xlsx`) must exist beforehand;
  `create_template()` creates an empty one carrying the workbook pattern
  expected by the writer: an `Invoices` sheet with table `tblInvoices`
  (column A: Invoice ID formula; B: Date; C: Issuer; D: Basket Total, a SUMIF
  formula; E: Items Total, a COUNTIF formula — the item count, not a sum) and
  an `Items` sheet with table `tblItems` (A: Invoice ID, B: Brand, C: Name,
  D: Quantity, E: Unit Price, F: Total, G: Code — missing trailing headers
  are migrated automatically). See `billocr/xlsx.py`.
- `--replicas N` sets the number of parallel items-OCR replicas. The default
  of 1 is conservative; the usable count is limited by free GPU memory at
  startup.
- `--branches` selects the quality mode: `a` (deterministic stages only),
  `b` (collapse turn only), or `both` (default, full cross-validation) — see
  [Quality modes](#quality-modes).
- Outputs: appended workbook rows, `<target>_timings.jsonl` (per-stage timing
  per image), and `bill_ocr.log` in the working directory (`BILL_OCR_LOG_FILE`
  relocates the log).

### Quality modes

The ensemble is the package's principal quality lever, and its breadth is
selectable per deployment through `--branches` (or `BILL_OCR_BRANCHES`):

| Mode | Agent turns / image | What runs per image | Trade-off |
| --- | --- | --- | --- |
| `a` | 1 (format turn) | Format turn over the transcript reading, then the deterministic tail: web searches, name aggregation, code attachment | No adjudication; the cheapest per-image cost |
| `b` | 1 (collapse turn) | One collapse turn — the agent reads the image plus both machine readings and performs its own searches | Everything carried by a single agent turn; no cross-validation |
| `both` | 3 (format, collapse, compare/merge) | Both branches concurrently, then a text-only compare/merge turn adjudicates disagreements | Full ensemble + adjudication — the default; the highest cost |

Two vocabulary notes. A *format turn* converts the transcript reading into a
structured record; a *collapse turn* reads the image plus both machine
readings and emits the record directly. The mode selects which processing
branches run, not which readers run: both OCR lanes (transcript and items)
operate in every mode, so replica memory cost is constant across modes.

`both` is the architectural default and the highest-quality configuration:
disagreements between the readings surface at the adjudication turn instead
of passing through silently. The narrower modes exist for deployments trading
adjudication coverage for throughput or token budget. Failure semantics
follow directly: records from unrun branches simply do not participate in
survivor selection.

### Library

```python
from pathlib import Path
from billocr.pipeline import run_batch

exit_code = run_batch(Path("photos/"), Path("invoices.xlsx"), replicas_n=2, branches="both")
```

The data contract and the workbook writer are usable independently:

```python
from billocr.schemas import InvoiceResponse, Item
from billocr.xlsx import append_invoices, create_template

create_template("invoices.xlsx")   # the workbook must exist with the expected tables
record = InvoiceResponse(
    # dates accept day-first bill formats; ISO YYYY-MM-DD is unambiguous
    name=None, date="2026-11-12", issuer="Store",
    items=[Item(brand="Nadec", name="Milk 1.5%", quantity=1,
                unit_price=8.5, total_price=8.5, code="6281009501499")],
    total=8.5,
)
append_invoices("invoices.xlsx", [record])   # -> ["INV-001"]
```

### Image preprocessing (optional)

The computer-vision rectification chain — document localization, perspective
unwrapping, mesh flattening, and enhancement — runs either as an integrated
batch stage or as a standalone writing pass:

```bash
# integrated: every photo is rectified before it reaches the OCR lanes
billocr <image|folder> <target.xlsx> --image-preprocess true \
    [--preprocess-workers N] [--no-flatten] [--diagnose DIR]

# standalone: rectified copies are written to an output directory
python -m billocr.preprocess <photos...> [-o DIR] [--workers N] [--diagnose DIR] [--limit N] [--no-flatten]
```

In integrated mode the loader rectifies each window-sized chunk through the
chain before admission into the OCR lanes (the transcript and items reader
streams; see [Architecture](#architecture)); every rectified result is
materialized as a JPEG in a per-run work directory that is removed when the
batch ends. Degradation is per image: a failed extraction falls back to the
original photograph, and a stage-level failure returns the whole chunk
unpreprocessed — preprocessing failures never abort the batch. The `[local]`
extra supplies the stack; requesting the stage without it fails fast at
startup with an explicit installation hint. Precedence matches `--branches`:
the explicit flag wins over `BILL_OCR_IMAGE_PREPROCESS`, which defaults to
`false` (originals feed the lanes unchanged).

Knob correspondence between the two invocations:

| Integrated flag | Standalone flag | Meaning |
| --- | --- | --- |
| `--image-preprocess true` | (the invocation itself) | enable the CV pass |
| `--preprocess-workers N` | `--workers N` | concurrent extractions (default 1) |
| `--no-flatten` | `--no-flatten` | skip mesh flattening (unwrap only) |
| `--diagnose DIR` | `--diagnose DIR` | diagnostic dashboards: at most five 3×3 sheets per run; requires matplotlib, which no extra ships (diagnostics disable gracefully without it) |
| - | `-o DIR` | standalone output directory (integrated mode uses a managed work directory) |
| - | `--limit N` | standalone batch cap |

#### How the rectification works

Per photograph, the chain executes the following stages:

1. **Localization.** YOLOS (`hustvl/yolos-small`) detects the bill region of
   interest; BiRefNet segments the document mask $M$ inside it, composited
   back to full-frame coordinates.
2. **Perspective unwrapping (stage 1).** A quadrilateral $Q = (q_1, ..., q_4)$
   is extracted from $M$ by polygon simplification of the largest contour
   (then of its convex hull; degenerate quads are rejected). The homography
   $H \in \mathbb{R}^{3 \times 3}$, defined up to scale, solving the four
   point correspondences $H\tilde{q}_i \sim c_i$ in homogeneous coordinates,
   warps $Q$ onto a rectangle ($c_i$: the destination rectangle's corners).
   The destination canvas is sized from where $M$
   actually projects rather than from $Q$ alone, so mask regions outside the
   quad are not clipped. When no trustworthy quad exists, the stage falls
   back to a rotation estimate plus per-row horizontal stretch.
3. **Mesh flattening.** Per-row edge profiles of the cleaned mask yield the
   left/right boundaries and the row spans $s(y)$; the output width is
   $w_{out} = \mathrm{clip}(\lceil p_{98}(s)\rceil,\ 32,\ 4096)$ and per-row
   scales are clamped to $[0.8, 1.25]$ times their median. Text baselines are
   detected on row ink-projection bands with robust polynomial fits; the
   vertical correction field interpolates the per-baseline deviations
   $c_k(x) = y_k(x) - t_k$ across rows, clips them to $\pm 6\%$ of the page
   height, and smooths them ($\sigma = 3$). The horizontal map is per-row
   affine without shear, $x' = l(y) + u \cdot s'(y)$ for $u \in [0, 1]$
   across the output width. Both fields compose into a single dense remap
   that is non-folding by construction: a cumulative-maximum enforcement
   keeps it monotone in both axes (the "monotone, no tearing" property);
   hole inpainting and mask cropping complete the stage.
   Fewer than three coherent baselines switch the vertical component off,
   and a tripped gate returns the stage's input unchanged.
4. **Enhancement.** Mask-aware percentiles, CLAHE and bilateral filtering
   over valid-mask pixels, then unsharp masking (sharpening); the result is
   8-bit grayscale.
5. **Downstream use.** In integrated mode the rectified frame replaces the original
   for every downstream consumer — both OCR lanes and the agent turns alike.

*Symbols used above: $M$ the document mask; $Q$ the detected quadrilateral;
$c_i$ the destination rectangle's corners; $s(y)$ the per-row ink span;
$p_{98}$ the 98th percentile; $y_k$, $t_k$ the curve and target row of
baseline $k$; $l(y)$, $s'(y)$ a row's left edge and clamped span; $\sigma$
the Gaussian smoothing width, in pixels.*

Each diagnostic sheet (`--diagnose`) traces one photograph through these
stages and reports the run's geometry beside the panels:

| Reported quantity | Meaning |
| --- | --- |
| `input / stage1 / output` | pixel dimensions (W x H) after each stage |
| `baselines` | text baselines detected in the stage-1 frame |
| `skew` | estimated page tilt in degrees, corrected before baseline detection |
| `bow gain` | median per-baseline gain: the consensus-gated absorption of residual line curvature (0.00 means rows are essentially straight, or the bow is incoherent across lines and therefore left untouched) |
| `max corr` | largest vertical baseline-correction displacement applied, in pixels |
| `out width` | the rectified output width $w_{out}$ |

![Dewarp diagnostics, first example](https://raw.githubusercontent.com/amgawishx/BillOCR/master/docs/examples/dewarp-dashboard-1.png)

![Dewarp diagnostics, second example](https://raw.githubusercontent.com/amgawishx/BillOCR/master/docs/examples/dewarp-dashboard-2.png)

*Panel order (row-major): the input photograph with its segmentation mask;
the detected perspective quad against the mask extent; the stage-1
rectification; the detected baselines with the estimated skew; the monotone
2-D dewarp mesh; the flattened output; the output mask; the output with mask
overlay. The monospace block beside the final panel reports the run's
geometry (glossary above).*

## Architecture

![BillOCR architecture](https://raw.githubusercontent.com/amgawishx/BillOCR/master/docs/architecture.svg)

Processing flow. Images enter through a sliding-window loader, which enforces
the memory cap (fixed at ten images in flight; module constant `INPUT_WINDOW`),
and are distributed across both OCR lanes: a strictly sequential transcript
reader (the configured local model or endpoint) and N parallel per-line items
readers. Branch A begins as soon as an image's transcript arrives; its agent
format turn overlaps any still-outstanding items decode (the items JSON is
awaited only where branch A consumes it). Branch B — a single collapse turn in
which the agent reads the image and both machine readings and performs web
searches on the barcodes itself — begins once both readings are available.
The two branches then execute concurrently. One text-only agent compare/merge
turn produces the final record, which is appended to the workbook together
with a per-image timings entry. The quality-mode selector (`--branches`; see
[Quality modes](#quality-modes)) governs how many branches participate; the
default `both` executes the full flow described here, while both OCR lanes
run in every mode.

### Failure semantics

- The transcript lane runs the configured transcript slot (`BILL_OCR_MODEL`:
  local model or endpoint). A failed reading is recorded for its image (one
  attempt per reading; no retries), and the batch proceeds — nothing reroutes
  mid-run.
- An items replica that exhausts its memory is retired for the remainder of
  the run: its worker keeps consuming the queue but immediately fails each
  subsequent items request, so affected images record that stage as failed
  while the remaining replicas continue undisturbed.
- When one branch fails, its error is recorded in the output while the
  surviving branch's valid result stands. If both branches answered and
  adjudication failed, the richer record wins: item count outranks branch
  identity, and branch A is preferred only among equally rich records.
  Provenance is recorded per image: the timings JSONL status field and the
  batch log name the source that supplied each record; the workbook carries
  no source column.
- An agent reply that is unparseable or schema-invalid is retried exactly
  once before the failure propagates; an invoice written with zero items
  carries `zero_items_review` in its timings entry and warns in the log.
- Unidentifiable results (neither header fields nor items) are skipped rather
  than written as empty rows, keeping the writer's slot search unambiguous.
- Per-stage failures are recorded per image; branch and worker boundaries
  contain exceptions (gathered with exception capture), so a failing stage
  degrades its image instead of aborting the batch.
- Identifier lookup degrades in two tiers: individual search hosts time out
  gracefully and name resolution falls back to the agent's own candidates,
  while a browser-launch failure is contained within branch A — the survivor
  machinery proceeds and the batch never aborts. Air-gapped runs therefore
  lose web-sourced names but keep machine-read ones.
- Pixel-decoded barcodes constitute an orthogonal third vote after the merge:
  a garbled item code is repaired from the camera read under conservative rules
  (rows are never fabricated; a valid reading is never demoted); scan
  unavailability leaves the textual codes untouched.

## Data contract

`billocr/schemas/response_types.py` defines the pipeline's single contract:
the prompts embed its generated JSON Schema, and every stage validates against
it. The schema is deliberately general-purpose — domain-neutral field names,
and every field nullable (unreadable = null, never invented).

| Field | Type | Notes |
| --- | --- | --- |
| `name` / `date` / `issuer` | string \| null | document header (dates accept day-first bill formats; ISO `YYYY-MM-DD` is unambiguous) |
| `total` | number \| null | printed grand total (informational) |
| `items[].brand`, `items[].name` | string \| null | line-item identity |
| `items[].quantity`, `items[].unit_price`, `items[].total_price` | number \| null | units sold and amounts |
| `items[].code` | string \| null, 3–64 characters | printed identifier in barcode/SKU form; payloads longer than 64 characters (full QR contents, for instance) do not fit the contract |

Adaptation to a target document type occurs in the Pydantic models; the
prompt schema regenerates automatically
(`billocr/schemas/generators/json_generator.py`). Shape-specific mechanics
remain optional: EAN-13 check-digit arbitration, for instance, activates only
when two readings disagree on 13-digit codes.

## Layout

```
src/billocr/
  pipeline.py                queue engine (loader/fanout/workers/branches)
  cli.py                     console front end: argparse, .env, logging setup
  processing.py              shared flow: JSON salvage, code attach/arbitration,
                             name resolution, collapse turn, compare/merge
  prompts.py                 the three agent turn prompts (schema embedded)
  web_search.py              camoufox/playwright identifier lookup, provider chain
  xlsx.py                    InvoiceResponse -> workbook rows (slot search)
  _logging.py                explicit, idempotent logging setup
  backends/
    dispatch.py              provider dispatch: one entry point per provider
    openai_compat.py           shared endpoint transport (shape detection, data URIs)
    local_ocr.py             transcript slot: local model or endpoint
    ocr_items.py             items slot: local VL model or endpoint (+ replicas)
    names.py                 name-aggregation slot: local text model or endpoint
    agent.py                 tool-capable agent endpoint (+ watchdog)
    barcodes.py              pixel barcode scanning (orthogonal code evidence)
    image_models.py          YOLOS ROI + BiRefNet segmentation (non-LLM neural stages)
    media.py                 shared data-URI encoding
  schemas/
    request_types.py         OpenAIRequest / ImageRequest shapes
    response_types.py        the data contract (see above)
    generators/json_generator.py  FlatSchema generator for the prompt contract
  preprocess/                optional photo-preprocessing package (CV only):
                             YOLOS ROI -> BiRefNet mask -> perspective unwrap
                             -> flattening -> inpaint -> enhancement -> deblur;
                             runs integrated behind --image-preprocess, or
                             standalone via python -m billocr.preprocess
tests/                       offline structural suite (no models/network/GPU)
docs/architecture.svg        the diagram above
docs/examples/               dewarp-dashboard-*.png preprocessing figures
docs/BillOCR.svg             package logo (README header)
.env.example                 every configuration variable, documented
pyproject.toml               packaging + dependency extras
```

## Configuration

Model slots and deployment policy are environment variables (`.env.example`
documents each one, including the offline switches). The required model slots
ship without defaults — everything else ships with working defaults. Unset
required variables raise an explicit error when the model loads. Prompt texts
are code constants (`prompts.py`; `OCR_ITEMS_PROMPT` / `ITEMS_ENDPOINT_PROMPT`
in the items backend), not environment variables: they adapt per model family,
not per deployment.

| Variable | Backend | Meaning | Default |
| --- | --- | --- | --- |
| `BILL_OCR_MODEL` | local_ocr | transcript slot: local checkpoint (hub id/path) **or** http(s) endpoint URL (**required**) | - |
| `BILL_OCR_ITEMS_MODEL` | ocr_items | items slot: same dual-shape value (**required**) | - |
| `BILL_OCR_NAMES_MODEL` | names | names slot: same dual-shape value (**required**) | - |
| `BILL_OCR_ENDPOINT_KEY` | slots | shared key for URL-valued slots | - |
| `BILL_OCR_ENDPOINT_MODEL` | slots | model name served at slot endpoints (required when any slot is URL-valued; validating endpoints reject an empty model name, most local servers ignore it) | `""` |
| `BILL_OCR_BRANCHES` | pipeline | quality mode `a`/`b`/`both` (`--branches` overrides) | `both` |
| `BILL_OCR_IMAGE_PREPROCESS` | pipeline | enable the CV preprocessing pass (`--image-preprocess` overrides) | `false` |
| `BILL_OCR_AGENT_URL` | agent | tool-capable agent endpoint (hermes-agent gateways commonly serve `127.0.0.1:8642/v1`) | `http://127.0.0.1:8000/v1` |
| `BILL_OCR_AGENT_MODEL` | agent | model name | `""` |
| `BILL_OCR_AGENT_KEY` | agent | API key (**required**) | - |
| `BILL_OCR_AGENT_TIMEOUT` | agent | hard wall-clock budget per turn (s) | `1200` |
| `BILL_OCR_BROWSER_PROFILE` | web_search | persistent browser profile dir | `~/.billocr-browser` |
| `BILL_OCR_BROWSER_OS` | web_search | camoufox OS argument | `windows` |
| `BILL_OCR_LOG_FILE` | logging | log file path (CLI entry points) | `./bill_ocr.log` |

Backend notes:

- **agent**: implements OpenAI chat completions with tools. Orphaned turns are
  terminated when the client socket closes: the watchdog enforces the timeout
  by closing the socket at the 50%/75% budget marks and re-prompting within the
  same session. Each call carries a fresh session identifier
  (`X-Agent-Session-Id`) so that identical prompts do not accumulate into one
  session. These semantics require a cooperating server: chat completions
  with tools, honoring `X-Agent-Session-Id` for session continuity, and
  terminating orphaned turns on client disconnect — the reference
  implementation is the hermes-agent gateway. A generic OpenAI-compatible API
  reproduces the calls but not the watchdog behavior.
- **local_ocr**: the transcript slot accepts a local transformers model or an
  http(s) endpoint; one attempt per image, failures recorded per image. Local
  images pass the prepare/sharpen/contrast chain; endpoint images travel as
  data URIs with the built-in instruction.
- **ocr_items**: the default task prompt is an upstream structured-parse
  instruction for receipts; `OCR_ITEMS_PROMPT` holds the task instruction of
  the configured model family. URL-valued configuration instead sends
  the explicit `ITEMS_ENDPOINT_PROMPT`, which states the per-line shape the
  parser consumes. The loaded class
  (`HunYuanVLForConditionalGeneration`) is the substitution point for another
  VL architecture.
- **openai_compat**: shared endpoint transport for URL-valued slots —
  value-shape detection, data-URI mapping, and single-call chat completions
  authenticated by the optional shared `BILL_OCR_ENDPOINT_KEY`. Every call is
  bounded: one attempt under a 600-second budget, so the sequential lanes
  never wait out a hung endpoint.
- Preprocessing models (public checkpoints; constants in
  `billocr/backends/image_models.py`): `hustvl/yolos-small` (ROI detection)
  and `ZhengPeng7/BiRefNet` (segmentation).

## Extending

Adding a backend follows the pattern established in `billocr/backends/`:

1. Create a module containing the slot's constants, a lazy `load_*()` (lazy
   loading is mandatory: large models are never loaded at import time, and
   heavy third-party imports remain inside the functions that require them,
   keeping the module light), a synchronous `*_transcribe(request)`, and an
   `async *_request(request)` (blocking work executes via `asyncio.to_thread`;
   the batch drives every backend on one event loop).
2. Add the provider string to `PROVIDERS` in `backends/dispatch.py` with a
   corresponding `case` (imports within the case preserve dispatch laziness).
3. Add the slot to the enumerated list in the `backends/__init__.py` docstring.

Prompt authoring constraints: prompts are assembled by concatenation and never
via `.format()` — the embedded JSON schema contains literal brace characters
that are incompatible with format-string substitution. Unreadable fields remain
null under the "absent = null, never invented" contract. Prompt constants are
SHA-256-pinned by `tests/test_prompts.py`: changing a prompt requires explicit
review and re-pinning the hash in the test — the pin makes drift impossible to
merge silently.

## Dependencies

Base install: `pydantic>=2` + `openpyxl>=3.1` (contract, validation, workbook
writer). Extras group the heavy stacks per deployment (`[endpoints]`,
`[local]`, `[web]`, `[all]`, `[dev]` — exact floors in `pyproject.toml`).
Tested combination (as of 2026-12): Python 3.14 / torch 2.14.1+cu126 /
transformers 5.22.2 / openai 3.63.0 / Pydantic 2.12.5 / opencv-python 5.0.0
(wheel `5.0.0.93`) / numpy 2.3.5 / pillow 12.0.0 / openpyxl 3.1.5 / camoufox
0.5.9 / playwright 1.58.0 / python-dotenv 1.2.4 / zxing-cpp 3.2.2. CUDA builds
of torch/torchvision come from the PyTorch index rather than PyPI and must
match the target GPU (`pip install torch --index-url
https://download.pytorch.org/whl/cu126`). Note on `[web]`: the pinned
`camoufox` package is now a compatibility shim — upstream renamed the project
to Camoucat in December 2026; the shim keeps `import camoufox` working, and
migrating to `camoucat` is tracked separately. Pixel barcode scanning employs
whichever engine is present: zxing-cpp (shipped with the `[local]` extra) is
preferred;
OpenCV's bundled detector serves as the fallback (verified on opencv-python
5.0.0; measured engine behavior and corpus limitations are documented in
`billocr/backends/barcodes.py`). A GPU is strongly recommended; the batch
inspects free VRAM at startup and issues a warning below 1 GB.

## Logging

The CLI entry points (`billocr`, `python -m billocr.preprocess`) invoke
`billocr._logging.setup_logging()` once at startup: one stderr stream handler
plus one file handler, attached idempotently to the root logger. The log file
defaults to `bill_ocr.log` in the working directory; `BILL_OCR_LOG_FILE`
relocates it. Library imports perform no logging configuration; applications
retain ownership of logging policy. File output is UTF-8 encoded, as the
Windows default locale cannot represent the Arabic text present in bill data.

## Development

```bash
pip install -e ".[all,dev]"
python -m pytest tests/ -q        # offline structural suite (~6 s, no models)
```

The suite is fully offline (faked backends, synthetic workbooks) and
constitutes the regression net for the quality-critical logic: prompt pins,
pairing and arbitration rules, workbook slot rules, retry/watchdog semantics,
quality-mode gating, endpoint-slot routing, and preprocessing-integration
fallbacks.
Model-level integration testing (real GPU backends against real documents) is
a manual gate outside CI. CI byte-compiles the tree and executes the suite
across Python 3.10/3.12/3.14 (`.github/workflows/ci.yml`).

## License

MIT — see [LICENSE](https://github.com/amgawishx/BillOCR/blob/master/LICENSE).

## AI Usage Disclaimer

The code in this repository was written with the assistance of AI coding
agents. The core architecture, the image-processing pipeline, and parts of the
core package were designed and written by the package's author and maintainer.
