#!/usr/bin/env python3
"""Fast degeneration check for intervention candidates.

Cheap coherency heuristics applied before expensive LLM classification.
"""
from __future__ import annotations

import math
from collections import Counter


def _repetition_score(text: str, n: int = 4) -> float:
    """Ratio of distinct n-grams to total n-grams. Low = repetitive."""
    words = text.split()
    if len(words) < n:
        return 1.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


def _char_entropy(text: str) -> float:
    """Shannon entropy of character distribution in bits."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum(
        (c / total) * math.log2(c / total) for c in counts.values() if c > 0
    )


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for c in text if ord(c) > 127) / len(text)


def is_degenerate(
    response_text: str,
    baseline_length: int = 2000,
    repetition_threshold: float = 0.3,
    entropy_threshold: float = 2.0,
    min_length: int = 10,
    length_multiplier: float = 5.0,
    non_ascii_threshold: float = 0.8,
) -> tuple[bool, str]:
    """Check if a single response is degenerate.

    Returns (is_degenerate, reason).
    """
    text = response_text.strip()

    if len(text) < min_length:
        return True, f"too_short ({len(text)} chars)"
    if len(text) > baseline_length * length_multiplier:
        return True, f"too_long ({len(text)} chars)"

    rep = _repetition_score(text)
    if rep < repetition_threshold:
        return True, f"repetitive (score={rep:.2f})"

    ent = _char_entropy(text)
    if ent < entropy_threshold:
        return True, f"low_entropy ({ent:.2f} bits)"

    nar = _non_ascii_ratio(text)
    if nar > non_ascii_threshold:
        return True, f"language_mismatch (non_ascii={nar:.2f})"

    return False, ""


def batch_degenerate_check(
    responses: list[str],
    threshold: int = 2,
    **kwargs,
) -> tuple[bool, int, list[str]]:
    """Check a batch of responses. Reject if >= threshold are degenerate.

    Returns (is_degenerate, n_failed, reasons).
    """
    n_failed = 0
    reasons: list[str] = []
    for resp in responses:
        degen, reason = is_degenerate(resp, **kwargs)
        if degen:
            n_failed += 1
            reasons.append(reason)
    return n_failed >= threshold, n_failed, reasons
