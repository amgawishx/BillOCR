"""Prompt integrity: sha256 byte-identity pins and structural properties.

The pins enforce the locking regime established during the refactoring era:
any modification to a prompt constant, whether accidental or deliberate,
causes a failure here. An intentional change requires explicit review and a
re-pin of the new hash in this file; silent rewriting is prohibited. The
schema pin likewise changes whenever the response contract changes.
"""

import hashlib
import json

from billocr import prompts
from billocr.schemas.generators.json_generator import FlatSchema
from billocr.schemas.response_types import InvoiceResponse

# Recorded on 2026-12-18 against the pre-refactor tree and verified identical
# after the package move (both sides recomputed from git HEAD during smoke
# gate B3).
PINS = {
    "FORMAT_PROMPT": "5a893732cb2b9f324576d7522fcfc56ba7bd111a74c6b2f0ac0f29e5ebf16747",
    "COLLAPSE_PROMPT_HEAD": "216e8e73a884b91bf96001c2f2b6de1dcde2d08a7b5551452e45ad7b245a64b0",
    "COLLAPSE_PROMPT_ITEMS": "b961c5d058e6d1efe4a55f287f28fbfb2781ffdd52be5d2c7ac7450027a0be08",
    "COMPARE_PROMPT_HEAD": "a054846454c7c8155fd1226aded0d43bc0a9cfaeb686c3c8166209efd1372375",
    "COMPARE_PROMPT_B": "a42aa77e21f0f921329504417ebe0a98b880238ae847c0de9ac48a09ce43c6b7",
}

SCHEMA_PIN = "b6c0c2ff6ed28aa6211e5db0b7b03106730eb689a7213b5a7371d8e51575c899"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_prompt_pins_unchanged():
    for name, pin in PINS.items():
        assert _sha(getattr(prompts, name)) == pin, (
            f"{name} drifted - if intentional, review and re-pin here"
        )


def test_schema_pin_unchanged():
    assert _sha(prompts.SCHEMA) == SCHEMA_PIN


def test_schema_matches_generated_contract():
    regenerated = json.dumps(
        FlatSchema().generate(InvoiceResponse.__pydantic_core_schema__),
        ensure_ascii=False,
    )
    assert prompts.SCHEMA == regenerated


def test_every_agent_head_embeds_the_schema():
    for name in ("FORMAT_PROMPT", "COLLAPSE_PROMPT_HEAD", "COMPARE_PROMPT_HEAD"):
        assert prompts.SCHEMA in getattr(prompts, name), name


def test_strict_output_rule_on_every_head():
    for name in ("FORMAT_PROMPT", "COLLAPSE_PROMPT_HEAD", "COMPARE_PROMPT_HEAD"):
        text = getattr(prompts, name)
        assert "STRICT OUTPUT RULE" in text, name
        assert "never prose" in text, name


def test_brand_splitting_rule_present():
    # Splitting the printed brand is a quality rule rather than a stylistic
    # one: it must persist through every future prompt revision on both
    # reading turns.
    for name in ("FORMAT_PROMPT", "COLLAPSE_PROMPT_HEAD"):
        text = getattr(prompts, name)
        assert "brand goes to the brand" in text, name
        assert "never invented, never guessed" in text, name


def test_no_unformatted_placeholders_left_in_prompts():
    # Prompts are assembled by concatenation; a residual template placeholder
    # indicates that .format() was applied to a brace-bearing string (the
    # characteristic mid-run KeyError failure mode of the parent project).
    for name in (*PINS, "SCHEMA"):
        text = getattr(prompts, name)
        for frag in ("{total", "{frac", "{elapsed", "{data", "{n}"):
            assert frag not in text, f"{name} contains unformatted {frag}"
