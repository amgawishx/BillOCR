"""agent: a tool-capable agent endpoint over OpenAI chat completions (the
[endpoints] extra). One fresh gateway session per request; reasoning
disabled; a hard wall-clock budget (BILL_OCR_AGENT_TIMEOUT) enforced by a
watchdog
that stops and re-prompts at the 50%/75% marks. Endpoint, model and key come
from BILL_OCR_AGENT_URL / _MODEL / _KEY."""

import logging
import os
import threading
import time
import uuid

from billocr.backends.media import data_uri_for
from billocr.schemas.request_types import OpenAIRequest

# Endpoint, model and key come from BILL_OCR_AGENT_URL / _MODEL / _KEY. The
# endpoint implements OpenAI chat completions and terminates an orphaned
# turn when its client socket closes (see README.md).
AGENT_BASE_URL = os.environ.get("BILL_OCR_AGENT_URL", "http://127.0.0.1:8000/v1")
AGENT_MODEL = os.environ.get("BILL_OCR_AGENT_MODEL", "")

# Hard cap for every agent request: AGENT_TIMEOUT seconds wall clock from the
# request's t0, across all attempts. Two mechanisms enforce it: (1) each
# attempt's httpx read timeout equals the remaining budget, so a turn still
# holding the socket at the cap fails with a ReadError and the gateway
# terminates the turn when the client socket closes; (2) the watchdog thread
# in _agent_call closes the request's own client at the 50%/75% marks - the
# same socket closure - so the turn is terminated and re-prompted early with
# an elapsed-time notice instead of consuming the entire budget. Every agent
# prompt also carries the exact duration (TIMEOUT_BUDGET_DIRECTIVE).
AGENT_TIMEOUT = float(os.environ.get("BILL_OCR_AGENT_TIMEOUT", "1200"))

# Attached to every agent prompt: the agent receives the exact timeout of
# its request in advance, enabling it to complete the work within budget.
TIMEOUT_BUDGET_DIRECTIVE = (
    "This request has a hard timeout of {total:.0f} seconds (wall clock "
    "from now). Work still running at the half or three-quarter mark is "
    "stopped and re-prompted to finish; at the full budget the turn dies. "
    "Fit the job inside that.\n\n"
)

# The watchdog's re-prompt prefix: appended to the original prompt when an
# agent turn resumes after a 50%/75% interruption (see _agent_call).
TIME_ELAPSED_DIRECTIVE = (
    "TIME BUDGET NOTICE: this is an unattended batch run with a hard "
    "{total:.0f}s timeout for this turn. A stop signal was sent to your "
    "in-flight work at the {frac}% mark (about {elapsed:.0f}s elapsed) and "
    "this request is your {n}-th of at most 3 attempts. Do NOT restart any "
    "work from scratch and do not run new searches unless the previous "
    "output was incomplete or malformed. Finish what you have and emit the "
    "complete requested output in this response.\n\n"
)

# Unattended operation: these turns execute without supervision within the
# batch. If the agent pauses on a clarification or confirmation request with
# no respondent available, the turn remains blocked until the AGENT_TIMEOUT
# read timeout elapses and the image's branch fails - therefore the prompt
# prohibits requesting any human input.
AFK_DIRECTIVE = (
    "This is an isolated, unattended automated run: no human is on the other "
    "side of this conversation. Never ask the user for confirmation, a "
    "decision, or a choice; never call clarify or any tool that waits for a "
    "human. When anything is ambiguous, decide it yourself, state the "
    "decision in your answer, and produce the complete requested output in "
    "this one response."
)

# The output-language directive follows the unattended-operation directive:
# the bills are Arabic, and the final pass must never render their fields in
# English; deployments in other markets omit this directive.
ARABIC_FIELDS_DIRECTIVE = (
    "Write every output field in Arabic, never in English: product name, "
    "brand name, and every other text field of the requested output must be "
    "in Arabic."
)


def _agent_api_key() -> str:
    """The agent endpoint's API key: $BILL_OCR_AGENT_KEY."""
    key = os.environ.get("BILL_OCR_AGENT_KEY")
    if not key:
        raise ValueError("BILL_OCR_AGENT_KEY is not set")
    return key


# sid -> the live client of that request (one per request, see load_agent),
# so that agent_shutdown can close each in-flight client at process exit.
_inflight_agent: dict = {}
_agent_inflight_lock = threading.Lock()


def agent_shutdown() -> None:
    """Closes agent connections before process exit: each in-flight request's
    own client is closed, terminating its TCP connection, and a conforming
    gateway terminates the orphaned turn when the transport disconnects, so
    a batch exit cannot orphan agent turns; invoked from the batch's finally
    block."""
    with _agent_inflight_lock:
        sids = sorted(_inflight_agent)
    for sid in sids:
        with _agent_inflight_lock:
            client = _inflight_agent.get(sid)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    if sids:
        logging.getLogger("agent").info(
            "shutdown: interrupted in-flight session(s) %s", sids
        )


def load_agent(timeout: float = AGENT_TIMEOUT):
    """Constructs a fresh OpenAI client per request - never shared: the
    watchdog terminates a running attempt by closing that request's own
    client, and a shared client would terminate every other in-flight agent
    request as well. The key is resolved lazily, never at import;
    ``timeout`` is this request's read timeout (the per-attempt remaining
    budget in _agent_call). The CLI invokes it without arguments at startup
    to fail fast on a missing BILL_OCR_AGENT_KEY."""
    # Key resolved before the heavy import: on a minimal installation a
    # missing BILL_OCR_AGENT_KEY must surface as a configuration error, not
    # an ImportError.
    key = _agent_api_key()
    from openai import OpenAI

    return OpenAI(
        base_url=AGENT_BASE_URL,
        api_key=key,
        max_retries=0,
        timeout=timeout,
    )


def _agent_watchdog(
    client, in_flight, fired, killed_at, mark, t0, deadline, sid, log
) -> None:
    """Watchdog for one attempt: sleeps until the mark (50 or 75) of the
    total budget measured from ``t0``; if the request is still in flight, it
    closes that request's own client - the socket closes and the gateway's
    disconnect handling terminates the session's turn accordingly (many
    gateways expose no interface for stopping a chat turn, so the socket
    closure constitutes the stop signal). Records the mark for the re-prompt
    notice."""
    target = t0 + (deadline - t0) * mark / 100
    time.sleep(max(0.0, target - time.monotonic()))
    if not in_flight.is_set() or time.monotonic() >= deadline:
        return
    try:
        client.close()
    except Exception:
        pass
    fired.append(mark)
    killed_at.append(mark)
    log.info(
        "session %s: watchdog stopped the live turn at the %d%% mark "
        "(%.0fs / %.0fs), re-prompting",
        sid, mark, time.monotonic() - t0, deadline - t0,
    )


def _agent_call(request: OpenAIRequest, content: list, sid: str, log) -> str:
    """One agent request with the watchdog.

    The hard cap is AGENT_TIMEOUT seconds wall clock from t0, across all
    attempts: each attempt's read timeout is the remaining budget, so the
    cap is never exceeded. Attempts map to the budget marks: attempt 1 runs
    0->50%; at 50% the watchdog stops the live turn (closing this request's
    own client, which the gateway's disconnect handler converts into a turn
    termination) and attempt 2 is re-prompted in the same session with a
    "50% of the budget elapsed" notice; at 75% the same procedure applies to
    attempt 3; thereafter no further notices are issued and only the hard cap
    remains. Every prompt carries the exact
    budget (TIMEOUT_BUDGET_DIRECTIVE). Re-prompting occurs only when the
    current attempt's watchdog fired, so a genuine failure (network,
    4xx/5xx, or the hard cap on attempt 3) propagates instead of being
    masked by an earlier mark."""
    t0 = time.monotonic()
    deadline = t0 + AGENT_TIMEOUT
    killed_at = []  # marks fired so far, for the re-prompt notices
    head = (
        AFK_DIRECTIVE
        + "\n\n"
        + ARABIC_FIELDS_DIRECTIVE
        + "\n\n"
        + TIMEOUT_BUDGET_DIRECTIVE.format(total=AGENT_TIMEOUT)
    )
    # scan for the text part exactly as _agent_transcribe validates it,
    # never assume positional order
    text = next((p.text for p in request.content if p.type == "text" and p.text), "") or ""
    for attempt in (1, 2, 3):
        # per-attempt read timeout = remaining budget to the hard cap
        budget_left = max(0.0, deadline - time.monotonic())
        client = load_agent(budget_left)
        in_flight = threading.Event()
        in_flight.set()
        with _agent_inflight_lock:
            _inflight_agent[sid] = client
        fired = []  # this attempt's watchdog records its mark here
        if attempt < 3:
            mark = 50 if attempt == 1 else 75
            threading.Thread(
                target=_agent_watchdog,
                args=(client, in_flight, fired, killed_at, mark, t0, deadline, sid, log),
                daemon=True,
            ).start()
        if attempt > 1:
            prompt = head + TIME_ELAPSED_DIRECTIVE.format(
                total=AGENT_TIMEOUT,
                frac=killed_at[-1],
                elapsed=time.monotonic() - t0,
                n=attempt,
            ) + text
        else:
            prompt = head + text
        content[0] = {"type": "text", "text": prompt}
        try:
            resp = client.chat.completions.create(
                model=AGENT_MODEL,
                # agent endpoint: disabling reasoning keeps this a direct
                # answer rather than a reasoning-oriented run
                extra_body={"model_options": {"reasoning": {"enabled": False}}},
                # Connection: close -> one TCP connection per request, always
                # closed on timeout/exit, so the gateway's disconnect handler
                # terminates the turn
                extra_headers={"X-Agent-Session-Id": sid, "Connection": "close"},
                messages=[{"role": "user", "content": content}],
                timeout=budget_left,
            )
            return resp.choices[0].message.content or ""
        except Exception:
            if not fired:
                # not attributable to this attempt's watchdog: a genuine
                # failure
                raise
            log.info(
                "session %s: the %d%%-mark stop cost attempt %d; re-prompting "
                "(attempt %d of 3)",
                sid, fired[0], attempt, attempt + 1,
            )
            continue
        finally:
            in_flight.clear()
            with _agent_inflight_lock:
                _inflight_agent.pop(sid, None)
            try:
                client.close()
            except Exception:
                pass
    # unreachable: every attempt either returns, re-prompts, or raises
    raise RuntimeError("agent attempt loop exited without a verdict")


def _agent_transcribe(request: OpenAIRequest) -> str:
    """One blocking agent request; the message content comprises the request
    parts, with reasoning disabled. The timeout and the 50%/75% watchdog are
    implemented in _agent_call."""
    # The text part is the prompt itself - no built-in default, so a missing
    # or empty value raises before any client is constructed.
    texts = [
        p.text
        for p in request.content
        if p.type == "text" and p.text and p.text.strip()
    ]
    if not texts:
        raise ValueError("agent request must carry a text part with the prompt")
    content: list = [{"type": "text", "text": texts[0]}]
    for part in request.content:
        if part.type == "image":
            if not part.image:
                raise ValueError("image part without image path")
            content.append(
                {"type": "image_url", "image_url": {"url": data_uri_for(part.image)}}
            )
        elif part.type == "image_url":
            content.append({"type": "image_url", "image_url": part.image_url})
    # Fresh gateway session per request: without an explicit identifier, the
    # gateway consolidates identical prompts into a single ever-growing
    # session (context accumulation, summarization, latency). Header
    # application is fail-open; the session record is created.
    sid = f"ocr-{uuid.uuid4().hex}"
    log = logging.getLogger("agent")
    log.info("session %s (timeout %.0fs, watchdog at 50%%/75%%)", sid, AGENT_TIMEOUT)
    return _agent_call(request, content, sid, log)


async def agent_request(request: OpenAIRequest) -> str:
    """Async wrapper for one agent turn (fresh gateway session, reasoning
    disabled); the request's text part serves as the prompt."""
    import asyncio

    return await asyncio.to_thread(_agent_transcribe, request)