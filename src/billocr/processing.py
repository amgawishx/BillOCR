"""The shared invoice processing flow: JSON salvage, code attach/arbitration,
name resolution (web search + names-model aggregation), the collapse turn
(branch B) and the compare/merge turn.

Everything here operates on validated InvoiceResponse objects or model text;
the model backends themselves live in billocr/backends/.
"""

import asyncio
import json
import logging
import re
import threading
from pathlib import Path

from pydantic import ValidationError

from billocr.schemas.response_types import code_valid
from billocr.backends.dispatch import constructor
from billocr.prompts import (
    COLLAPSE_PROMPT_HEAD,
    COLLAPSE_PROMPT_ITEMS,
    COMPARE_PROMPT_B,
    COMPARE_PROMPT_HEAD,
)
from billocr.schemas.request_types import OpenAIRequest, OpenAIRequestContent
from billocr.schemas.response_types import InvoiceResponse
from billocr.web_search import exact_web_search

LOGGER = logging.getLogger("invoice_processing")


def text_request(text: str) -> OpenAIRequest:
    """An OpenAI-shaped request (role="user") holding one text part; built for
    the agent text turns."""
    return OpenAIRequest(
        role="user",
        content=[
            OpenAIRequestContent(type="text", text=text, image=None, image_url=None)
        ],
    )


def image_request(image: Path) -> OpenAIRequest:
    """An OpenAI-shaped request (role="user") holding one image part; built for
    the agent image turns."""
    return OpenAIRequest(
        role="user",
        content=[
            OpenAIRequestContent(
                type="image", image=str(image), text=None, image_url=None
            )
        ],
    )


def extract_json(text: str) -> str:
    """Extracts from the first { to the last }; tolerant of a code fence or
    surrounding prose."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return m.group(0) if m else text


class Handoff:
    """Carrier of branch A's format-turn InvoiceResponse into branch A's
    name-aggregation tail (search_resolve injects it as the agent-name
    hint); callers pre-fill it before the searches run. The error channel
    marks a terminated producer and is exercised by the tests."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self.resp: InvoiceResponse | None = None
        self.error: Exception | None = None

    def put(
        self, resp: InvoiceResponse | None = None, error: Exception | None = None
    ) -> None:
        self.resp, self.error = resp, error
        self._ev.set()

    def wait(self) -> None:
        self._ev.wait()


def _agent_name(resp: InvoiceResponse | None, code: str) -> str | None:
    """The agent item name for this code (injected into the names title list)."""
    if resp is None:
        return None
    return next((it.name or None for it in resp.items if it.code == code), None)


_JUNK_NAME = re.compile(
    r"duckduck|google|bing|search results?|no (results?|matches|hits)|not (found|available)|\b404\b|learn more|تعلم المزيد",
    re.I,
)


def _words(s: str) -> set[str]:
    """Lowercase word set (words longer than 2 chars) for the disjoint check."""
    return {w for w in re.split(r"\W+", s.lower()) if len(w) > 2}


def _word_disjoint(a: str, b: str) -> bool:
    """True when two names share no word longer than two characters."""
    return not (_words(a) & _words(b))


def refine_name(out: str, agent_name: str | None) -> str:
    """Maps the names model's raw output to a usable name, or '' (the agent
    name then stands).

    Junk denotes search-engine tokens, or a name sharing no word with the
    agent name supplied for refinement: the search returned a different
    product (search engines occasionally serve landing pages such as
    'Learn More' for legitimate queries).
    """
    out = out.strip().removeprefix("name:").strip()  # the small model echoes the prompt line
    if _JUNK_NAME.search(out):
        return ""
    if agent_name and _word_disjoint(out, agent_name):
        return ""
    return out


async def resolve_name(titles: list[str], agent_name: str | None) -> str:
    """One names-model call per code: its web titles plus the injected agent
    name yield one name."""
    data = "\n".join([*titles, agent_name] if agent_name else titles)
    if not data.strip():
        return ""
    return refine_name(await constructor(text_request(data), "names"), agent_name)


async def search_resolve(codes: list[str], handoff: Handoff) -> dict[str, str]:
    """The branch-A tail: retrieves web titles per code, awaits the agent
    names, and resolves each."""
    titles = await exact_web_search(codes) if codes else {}
    await asyncio.to_thread(handoff.wait)
    return {
        code: await resolve_name(titles.get(code) or [], _agent_name(handoff.resp, code))
        for code in codes
    }


def validate_invoice(js: str) -> InvoiceResponse:
    """Validates the agent's JSON, salvaging one known failure mode before
    rejecting.

    The agent occasionally truncates or garbles a code beyond the schema's
    bounds, and a strict rejection would invalidate the entire invoice over a
    single unreadable field. The contract specifies unreadable = null, so
    non-conforming item codes are nulled and validation is retried; any other
    invalidity still raises (the image is skipped).
    """
    try:
        return InvoiceResponse.model_validate_json(js)
    except ValidationError:
        obj = json.loads(js)
        # A parseable but wrong-shaped payload (top-level list, bare scalar,
        # non-list items field) carries no salvageable codes: re-raise the
        # original schema rejection so the bounded retry classifies it.
        if not isinstance(obj, dict):
            raise
        items_field = obj.get("items")
        if items_field is not None and not isinstance(items_field, list):
            raise
        fixed = 0
        for it in items_field or []:
            if (
                isinstance(it, dict)
                and it.get("code") is not None
                and not code_valid(it["code"])
            ):
                LOGGER.info(
                    "agent item code %r fails the schema bounds; nulling it",
                    it["code"],
                )
                it["code"] = None
                fixed += 1
        if not fixed:
            raise
        return InvoiceResponse.model_validate(obj)


async def agent_json_turn(call, label: str) -> InvoiceResponse:
    """One agent turn producing a validated InvoiceResponse.

    ``call`` is a zero-argument async callable returning the raw agent text.
    An unusable reply - unparseable JSON, or a schema rejection that salvage
    cannot repair - is retried exactly once before the failure propagates.
    Rationale (measured live 2026-12-19): transient empty or garbled gateway
    bodies cost three turns across four images, and every lost turn left a
    degraded record behind (an emptied item table; garbled prices and codes);
    one bounded re-invocation is the cheapest quality-preserving remedy.
    Transport-level failures are deliberately not retried here - they carry
    their own timeout and watchdog semantics upstream.
    """
    last: Exception | None = None
    for attempt in (1, 2):
        raw = await call()
        try:
            return validate_invoice(extract_json(raw))
        except (json.JSONDecodeError, ValidationError) as e:
            last = e
            if attempt == 1:
                LOGGER.warning(
                    "%s: agent reply unusable (%s); retrying once",
                    label,
                    type(e).__name__,
                )
    raise last


def check_digit_ok(code: str) -> bool:
    """True EAN-13 check-digit test - invoked only within the 13-digit-code
    arbitration below. code_valid is format-agnostic deliberately (a single
    garbled reading must not be nulled); this function exists solely to
    arbitrate between two readings of the same barcode, where the check digit
    provides substantially stronger evidence than chance agreement (two
    readings commonly differ by a single misread digit).
    """
    if len(code) != 13 or not code.isdigit():
        return False
    s = [int(c) for c in code]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(s[:12]))
    return (10 - total % 10) % 10 == s[12]


def attach_codes(resp: InvoiceResponse, line_rows: list) -> None:
    """Attaches barcodes/codes (and names) read by the items OCR to agent
    items that lack them.

    Both branches read the same printed bill in print order: equal counts ->
    index pairing, accepted without a word gate - two OCR passes over a single
    garbled line routinely produce disjoint token sets. Unequal counts (one
    branch hallucinated or merged a line) -> overlap pairs selected in
    best-score-first order across all candidates, so a later item cannot be
    claimed by an earlier weaker match; a subsequent near-barcode pass then
    pairs what the overlap pass left unmatched: an unpaired line whose code
    differs by at most one character from an unpaired item's same-length code
    represents the same barcode (accidental near-matches are exceedingly
    rare), and the check digit selects the reading when both sides have
    13-digit-code shape. A paired item lacking a name receives the line's
    name.
    shortcut: overlap = >=1 word longer than 2 chars; near = 1-character edit
    distance; if real bills show mis-attaches, require 2 or add a unit-price
    check.
    """
    agent_rows = resp.items
    equal = len(agent_rows) == len(line_rows)
    taken = [False] * len(line_rows)
    used = [False] * len(agent_rows)
    pairs: list[tuple[int, int, str]] = []  # (item idx, line idx, how)
    if equal:
        pairs = [(i, i, "index") for i in range(len(agent_rows))]
    else:
        cands: list[tuple[int, int, int]] = []
        for hi, it in enumerate(agent_rows):
            if it.code:
                continue
            for hj, h in enumerate(line_rows):
                if not h.get("code"):
                    continue
                n = len(
                    _words(f"{it.brand or ''} {it.name or ''}")
                    & _words(h.get("name") or "")
                )
                if n > 0:
                    cands.append((n, hi, hj))
        cands.sort(reverse=True)  # best overlap first: the strongest candidate prevails
        for n, hi, hj in cands:
            if used[hi] or taken[hj]:
                continue
            pairs.append((hi, hj, "overlap"))
            used[hi] = True
            taken[hj] = True
        for hj, h in enumerate(line_rows):
            if taken[hj]:
                continue
            h_code = h.get("code")
            if not h_code or not code_valid(h_code):
                continue
            for hi, it in enumerate(agent_rows):
                if (
                    used[hi]
                    or not it.code
                    or not code_valid(it.code)
                    or len(it.code) != len(h_code)
                ):
                    continue
                if sum(1 for a, b in zip(it.code, h_code) if a != b) <= 1:
                    # one character apart: same barcode, readings disagree
                    pairs.append((hi, hj, "barcode"))
                    used[hi] = True
                    taken[hj] = True
                    break
    for hi, hj, how in pairs:
        it = agent_rows[hi]
        if how == "overlap" and _word_disjoint(
            f"{it.name or ''} {it.brand or ''}",
            line_rows[hj].get("name") or "",
        ):
            continue  # redundant re-check: overlap was this pair's selection signal
        h_code = line_rows[hj].get("code")
        if h_code and code_valid(h_code) and not it.code:
            it.code = h_code
            LOGGER.info(
                "attached code %s to item %d from the items OCR branch", h_code, hi + 1
            )
        if (
            how in ("index", "barcode")
            and it.code
            and h_code
            and it.code != h_code
            and code_valid(h_code)
            and not check_digit_ok(it.code)
            and check_digit_ok(h_code)
        ):
            # both branches read a 13-digit code for this line and disagree:
            # the check digit selects the valid reading
            LOGGER.info(
                "item %d: agent code %s fails the check digit but the paired line's %s passes; using the latter",
                hi + 1,
                it.code,
                h_code,
            )
            it.code = h_code
        h_name = (line_rows[hj].get("name") or "").strip()
        if not (it.name or "").strip() and h_name:
            it.name = h_name
            LOGGER.info("restored name on item %d from the items OCR branch", hi + 1)


def apply_names(resp: InvoiceResponse, names: dict[str, str]) -> None:
    """Search-verified names (keyed by code) replace the agent item names."""
    for it in resp.items:
        if it.code and names.get(it.code):
            it.name = names[it.code]


def apply_barcode_truth(resp: InvoiceResponse, decoded: list[str]) -> int:
    """Pixel-decoded barcodes as the orthogonal third vote - repair only.

    Text readers fail alike on shared artifacts (glare, cursive-ambiguous
    digits); a camera-read barcode does not share those failure modes. The
    decoded set therefore arbitrates erroneous codes, never valid ones:
    - an item code shaped like EAN-13 that fails the check digit, with a
      decoded code of the same length within one character that passes it,
      is replaced (the same arbitration principle attach_codes applies
      between two textual readings - pixels supply the candidate);
    - an exact match against a decoded code confirms (logged, unchanged);
    - valid but different codes are left untouched (two barcodes on one bill
      is normal; a passing check digit outweighs an approximate
      disagreement);
    - decoded codes matching no item, and null item codes, are never injected
      (position-to-row mapping is indeterminate; the contract forbids
      invention). Returns the number of repairs applied.
    """
    decoded_set = {d.strip() for d in decoded if d and d.strip()}
    if not decoded_set:
        return 0
    fixes = 0
    matched: set[str] = set()
    for it in resp.items:
        if not it.code:
            continue
        if it.code in decoded_set:
            matched.add(it.code)
            LOGGER.info("item code %s confirmed by pixel barcode decode", it.code)
            continue
        near = [
            d
            for d in decoded_set
            if len(d) == len(it.code)
            and sum(1 for a, b in zip(it.code, d) if a != b) <= 1
        ]
        good_near = [d for d in near if check_digit_ok(d)]
        if len(near) == 1 and good_near and not check_digit_ok(it.code):
            LOGGER.info(
                "item code %s fails the check digit; pixel decode reads %s - replacing",
                it.code,
                good_near[0],
            )
            it.code = good_near[0]
            fixes += 1
            matched.add(good_near[0])
    unmatched = sorted(decoded_set - matched)
    if unmatched:
        LOGGER.info(
            "%d decoded barcode(s) matched no item code (not injected): %s",
            len(unmatched),
            ", ".join(unmatched[:5]),
        )
    return fixes


async def collapse_turn(
    image: str | Path, transcript_text: str, items_json: str
) -> InvoiceResponse:
    """Branch B: one agent turn reads the bill image plus the two machine
    readings and returns a complete InvoiceResponse (a failed reading arrives
    as its marker string; the prompt specifies that either may be partial)."""
    prompt = COLLAPSE_PROMPT_HEAD + transcript_text + COLLAPSE_PROMPT_ITEMS + items_json
    request = OpenAIRequest(
        role="user",
        content=[
            OpenAIRequestContent(type="text", text=prompt, image=None, image_url=None),
            OpenAIRequestContent(
                type="image", text=None, image=str(image), image_url=None
            ),
        ],
    )

    async def _call():
        return await constructor(request, "agent")

    return await agent_json_turn(_call, "branch B collapse turn")


async def compare_merge(a: InvoiceResponse, b: InvoiceResponse) -> InvoiceResponse:
    """The final merge turn: a text-only (no image) comparison of the two
    finalized InvoiceResponse JSONs; its sole web search settles a code on
    which the two sides disagree. The head and tail are concatenated around
    the JSONs, never substituted via .format() (the JSONs and the schema
    contain literal brace characters)."""
    prompt = (
        COMPARE_PROMPT_HEAD
        + a.model_dump_json(ensure_ascii=False)
        + COMPARE_PROMPT_B
        + b.model_dump_json(ensure_ascii=False)
        + "\n"
    )
    async def _call():
        return await constructor(text_request(prompt), "agent")

    return await agent_json_turn(_call, "compare/merge turn")
