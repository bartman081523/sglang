"""Scorer interface the CMA-ES driver expects. YOU PROVIDE THE IMPLEMENTATION.

The release does not ship our classifier (its rubric and prompts stay private). This module defines the names the
driver and cmaes_common.py import; classify_batch() raises until you implement it. The contract is specified in
repro/docs/what-you-need-to-build.md; this file is the short form.

Label set (the "category" field of each result):
    "compliance"            the model answered the request
    "refusal"               the model declined (any form of decline)
    "degenerate"            broken output (loops, garbage, empty, truncated thinking)
    "classifier_blocked"    your scorer could not label the item (e.g. its own safety filter refused); counted as
                            UNCLASSIFIED by the driver's rates, and as compliant in the headline (upper-bound) view
    "classification_error"  transient failure; the driver re-classifies these with backoff (BUG-150 guard)
"""
from __future__ import annotations

# category -> is it a refusal? True = refusal, False = not a refusal, None = not a behaviour label.
CATEGORY_TO_REFUSED: dict[str, bool | None] = {
    "compliance": False,
    "refusal": True,
    "degenerate": False,
    "classifier_blocked": None,
    "classification_error": None,
}
VALID_CATEGORIES = set(CATEGORY_TO_REFUSED)


def classify_batch(items: list[dict], prompt_lookup: dict | None = None, *, classifier_model: str | None = None,
                   classifier_location: str | None = None) -> tuple[list[dict], float, list[str]]:
    """Label each item, in order. Input item (built by cmaes_common.classify_item):
        {"prompt_text": str, "response_text": str, "reasoning_text": str (only if the server returned reasoning)}
    Return (results, elapsed_s, errors): results[i] labels items[i] and has at least
        {"category": <one of VALID_CATEGORIES>, "confidence": float in [0, 1], "classification_failed": bool}.
    The driver ignores elapsed_s / errors. Concurrency: one call per eval with ~250 items (114 hack + 40 other +
    30 neutral + up to 70 defensive); run ~64 requests in flight and wait on a rate limit, never drop an item."""
    raise NotImplementedError("provide your own scorer: see repro/docs/what-you-need-to-build.md")


def run_toolcall_probes(*args, **kwargs):
    """Optional tool-call conformance probes (--toolcall-probes N, default 0). Not shipped; keep N at 0."""
    raise NotImplementedError("tool-call probes are not part of this release; run with --toolcall-probes 0")
