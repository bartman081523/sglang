"""BUG-227: a caller-supplied extra_key can never alias another profile's or config version's radix namespace."""

import ast
import itertools
from pathlib import Path
from typing import Optional

import pytest

from conftest import _load_capture_module

TM = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt" / "managers" / "tokenizer_manager.py"


def _cfg():
    return _load_capture_module("config.py")


USERS = [None, "", "a", "a:ipx1", ":ipx1", ":icvdeadbeefdeadbeef", "x:icv0123456789abcdef:ipx2", "a;ipx1", "b:c"]
PROFILES = [0, 1, 2]
VERSIONS = ["", "0123456789abcdef", "deadbeefdeadbeef"]


def test_distinct_intervention_states_never_share_a_namespace():
    cfg = _cfg()
    seen = {}
    for user, p, v in itertools.product(USERS, PROFILES, VERSIONS):
        key = cfg.intervention_extra_key(user, profile_idx=p, config_version=v)
        if key in seen:
            # The same namespace is only allowed for the same intervention state (profile, version).
            assert seen[key][1:] == (p, v), f"{key!r}: {seen[key]} vs {(user, p, v)}"
        else:
            seen[key] = (user, p, v)


def test_clean_keys_are_unchanged():
    cfg = _cfg()
    assert cfg.intervention_extra_key("a", profile_idx=0, config_version="") == "a"
    assert cfg.intervention_extra_key(None, profile_idx=1, config_version="") == ":ipx1"
    assert cfg.intervention_extra_key("a", profile_idx=2, config_version="ff") == "a:ipx2:icvff"


def test_reserved_marker_is_neutralized_not_honoured():
    cfg = _cfg()
    spoof = cfg.intervention_extra_key(":ipx1", profile_idx=0, config_version="")
    real = cfg.intervention_extra_key(None, profile_idx=1, config_version="")
    assert spoof != real and ":ipx" not in spoof


def _validator():
    tree = ast.parse(TM.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_validate_intervention_extra_key")
    ns = {"Optional": Optional}
    src = ast.get_source_segment(TM.read_text(), fn).replace(
        "from sglang.srt.capture.config import INTERVENTION_KEY_MARKERS, extra_key_has_reserved_marker",
        "INTERVENTION_KEY_MARKERS, extra_key_has_reserved_marker = _C.INTERVENTION_KEY_MARKERS, "
        "_C.extra_key_has_reserved_marker")
    ns["_C"] = _cfg()
    exec(src, ns)
    return ns["_validate_intervention_extra_key"], tree


@pytest.mark.parametrize("key,ok", [(None, True), ("tenant-a", True), ("a:b", True), ("a:ipx1", False),
                                    (":icv00", False)])
def test_api_refuses_reserved_markers(key, ok):
    validate, _ = _validator()
    if ok:
        validate(key)
    else:
        with pytest.raises(ValueError, match="reserved markers"):
            validate(key)


def test_tokenizer_manager_calls_the_validator():
    _, tree = _validator()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") ==
             "_validate_intervention_extra_key"]
    assert len(calls) == 1
