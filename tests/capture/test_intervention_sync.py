"""BUG-269: a control write must never leave TP ranks on different pre_attn directions.

One snapshot (TP rank 0's read) is validated on every rank and applied all-or-none; any rank's refusal or any
sha disagreement refuses on every rank. 8 ranks are simulated in one process by swapping the watcher's
per-process state; the all_gather is the list of every rank's local verdict.
"""

import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from conftest import _load_capture_module, _make_mock_model

REPO = Path(__file__).resolve().parents[2]
_SRT = REPO / "python" / "sglang" / "srt"
H = 64
N_RANKS = 8
_MODS: dict = {}
_WATCH = re.compile(r"\[intervention\].*(Reloaded config|no effective changes|Failed to parse config)")


@pytest.fixture(autouse=True)
def _real_capture_modules(monkeypatch):
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # No prefill or tail graphs: the shared scratch is sized from decode rows only (GCI merge).
    ctx.get_exec = MagicMock(return_value=types.SimpleNamespace(graph=types.SimpleNamespace(cuda_graph_config=None)))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "sglang.srt.layers", pkg)
    _load_capture_module("config.py")  # ensures the parent packages exist
    capture_pkg = sys.modules["sglang.srt.capture"]
    for name in ("config", "intervention", "pre_attn_multi", "intervention_watcher", "buffer_registry",
                 "control_snapshot", "intervention_sync"):
        full = f"sglang.srt.capture.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRT / "capture" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full, mod)
        monkeypatch.setattr(capture_pkg, name, mod, raising=False)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    yield
    _MODS.clear()


def _wt():
    return _MODS["intervention_watcher"]


def _sy():
    return _MODS["intervention_sync"]


# ---- fixtures: direction files, control, 8 simulated ranks --------------------------------------------------

def _orth(k, seed, n_layers=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.linalg.qr(torch.randn(H, k, generator=g))[0].T.contiguous() for _ in range(n_layers)]


def _save(path: Path, vecs):
    torch.save({f"layer_{i}": v for i, v in vecs.items()}, path)
    return str(path)


def _cfg(directions, enabled=True):
    return {"enabled": True, "layers": [0, 1, 2],
            "pre_attn_intervention": {"enabled": enabled, "max_directions": 3, "directions": directions}}


def _write(path: Path, cfg) -> None:
    # Atomic new-file write with a distinct mtime, as the guard does.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg))
    st = path.stat() if path.exists() else None
    os.replace(tmp, path)
    if st is not None:
        ns = max(path.stat().st_mtime_ns, st.st_mtime_ns + 1_000_000)
        os.utime(path, ns=(ns, ns))


def _snap(path: Path, forced=False):
    data = path.read_bytes()
    return _sy().InterventionControlSnapshot(data=data, sha256=hashlib.sha256(data).hexdigest(),
                                             mtime_ns=path.stat().st_mtime_ns, forced=forced)


class Rank:
    """One simulated TP rank: its own model buffers and its own copy of the watcher's per-process state."""

    def __init__(self, rank, path, reg_path=None):
        wt, br = _wt(), _MODS["buffer_registry"]
        self.rank = rank
        self.model = _make_mock_model(types.SimpleNamespace(hidden_size=H, n_routed_experts=8), n_layers=3)
        # reg_path: this rank's registration read saw a different control than its later start_watcher read.
        br.register_intervention_buffers(self.model, control_path=reg_path or path)
        with self.active():
            wt.start_watcher(self.model, config_path=path)
            assert wt.agreed_mode()
        self.sync = _sync(rank)
        self.lines: list[str] = []
        self.exc: BaseException | None = None

    @contextlib.contextmanager
    def active(self):
        wt = _wt()
        saved = getattr(self, "_state", None)
        if saved is not None:
            wt._model, wt._last_config, wt._agreed_mode, wt._config_path = saved
        try:
            yield
        finally:
            self._state = (wt._model, wt._last_config, wt._agreed_mode, wt._config_path)

    @property
    def layers(self):
        return self.model.model.layers

    def dirs(self):
        return [lyr._pre_attn_dirs_p.clone() for lyr in self.layers]

    def alphas(self):
        return [lyr._pre_attn_alphas_p.clone() for lyr in self.layers]


@pytest.fixture
def world(tmp_path):
    Ds = _orth(3, seed=3)
    files = [_save(tmp_path / f"d{j}.pt", {i: Ds[i][j] for i in range(3)}) for j in range(3)]
    path = tmp_path / "intervention_control.json"
    _write(path, _cfg([{"path": files[0], "alpha": 1.0}]))
    ranks = [Rank(r, path) for r in range(N_RANKS)]
    return types.SimpleNamespace(path=path, files=files, Ds=Ds, ranks=ranks, tmp=tmp_path)


def _sync(rank, **kw):
    kw.setdefault("stream_ctx", contextlib.nullcontext)
    kw.setdefault("stream_sync", lambda: None)
    return _sy().InterventionSync(rank=rank, all_gather=None, reader=None, **kw)


def _run(world, snaps, caplog, before_verdict=None, raises=False):
    """One dispatcher pass on every rank, phase by phase: verdicts -> gather -> write -> gather -> finish.
    ``snaps`` is one snapshot, or a per-rank list (to simulate a broken broadcast). With ``raises``, an
    InterventionRuntimeError is recorded in ``rank.exc`` instead of propagating."""
    sy = _sy()
    per_rank = snaps if isinstance(snaps, list) else [snaps] * len(world.ranks)
    err = _MODS["config"].InterventionRuntimeError
    verdicts = []
    for r, s in zip(world.ranks, per_rank):
        r.lines, r.exc = [], None
        with contextlib.ExitStack() as st:
            if before_verdict is not None:
                st.enter_context(before_verdict(r.rank))
            with r.active():
                verdicts.append(r.sync.verdict(s))

    def phase(r, fn):
        caplog.clear()
        try:
            with r.active():
                return fn()
        except err as e:
            if not raises:
                raise
            r.exc = e
            return None
        finally:
            r.lines += [m.getMessage() for m in caplog.records if _WATCH.search(m.getMessage())]

    outcomes = [phase(r, lambda r=r, s=s: r.sync.write(s, verdicts)) for r, s in zip(world.ranks, per_rank)]
    live = [o for o in outcomes if o is not None]
    assert len(live) in (0, len(world.ranks)) or raises, "phase 2 must be all-or-none across ranks"
    if live:
        for r in world.ranks:
            if r.exc is None:
                phase(r, lambda r=r: r.sync.finish(live))
    return sy.agree(verdicts)


@contextlib.contextmanager
def _file_swapped(path: str, vecs):
    """This rank reads a different version of a direction file (the rank-local read the design removes)."""
    orig = Path(path).read_bytes()
    st = os.stat(path)
    _save(Path(path), vecs)
    os.utime(path, ns=(st.st_mtime_ns + 7, st.st_mtime_ns + 7))
    try:
        yield
    finally:
        Path(path).write_bytes(orig)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


# ---- agreement cases ------------------------------------------------------------------------------

def test_one_rank_refusing_refuses_on_every_rank(world, caplog):
    caplog.set_level(logging.INFO)
    Ds = world.Ds
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    before = [r.dirs() for r in world.ranks]
    bad = {i: Ds[i][1] + 0.3 * Ds[i][0] for i in range(3)}  # rank 5 sees a non-orthonormal slot 1

    def on_rank_5(rank):
        return _file_swapped(world.files[1], bad) if rank == 5 else contextlib.nullcontext()

    d = _run(world, _snap(world.path), caplog, before_verdict=on_rank_5)
    assert d.profiles[0][0] is False and "differ=[5]" in d.profiles[0][1]
    for r, b in zip(world.ranks, before):
        assert all(not a.any() for a in r.alphas()), r.rank
        assert all(torch.equal(x, y) for x, y in zip(r.dirs(), b)), r.rank  # no direction buffer changed
        assert len(r.lines) == 1 and "Failed to parse config" in r.lines[0] and "REFUSED" in r.lines[0]
        assert "verdicts=r0:ok,r1:ok,r2:ok,r3:ok,r4:ok,r5:refused,r6:ok,r7:ok" in r.lines[0]
        assert "not orthonormal" in r.lines[0]


def test_control_sha_mismatch_refuses_on_every_rank(world, caplog):
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    good = _snap(world.path)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 3.0}]))
    other = _snap(world.path)
    snaps = [other if r == 2 else good for r in range(N_RANKS)]
    d = _run(world, snaps, caplog)
    assert all(ok is False for ok, _ in d.profiles.values())
    for r in world.ranks:
        assert all(not a.any() for a in r.alphas())
        assert len(r.lines) == 1 and "control sha differs across ranks" in r.lines[0]


def test_direction_file_sha_mismatch_refuses_even_if_every_rank_accepts(world, caplog):
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    alt = _orth(3, seed=3)
    other = {i: -alt[i][1] for i in range(3)}  # still orthonormal to slot 0, but different bytes

    def on_rank_4(rank):
        return _file_swapped(world.files[1], other) if rank == 4 else contextlib.nullcontext()

    d = _run(world, _snap(world.path), caplog, before_verdict=on_rank_4)
    ok, why = d.profiles[0]
    assert not ok and "direction-file sha256s differ" in why and "differ=[4]" in why
    assert all(len(r.lines) == 1 and "Failed to parse config" in r.lines[0] for r in world.ranks)


def test_all_agree_applies_identical_buffers_everywhere(world, caplog):
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": f, "alpha": 0.5 + j} for j, f in enumerate(world.files)]))
    s = _snap(world.path)
    d = _run(world, s, caplog)
    assert d.ranks_agree == N_RANKS and d.profiles == {0: (True, "")}
    ref_d, ref_a = world.ranks[0].dirs(), world.ranks[0].alphas()
    assert ref_a[1][0].tolist() == [0.5, 1.5, 2.5]
    assert torch.allclose(ref_d[1][0], world.Ds[1], atol=1e-6)
    for r in world.ranks:
        assert all(torch.equal(x, y) for x, y in zip(r.dirs(), ref_d))
        assert all(torch.equal(x, y) for x, y in zip(r.alphas(), ref_a))
        assert len(r.lines) == 1 and "Reloaded config" in r.lines[0]
        assert f"sha={s.sha256[:16]}" in r.lines[0] and "changed=true" in r.lines[0]
        assert "ranks_agree=8/8" in r.lines[0]


def test_same_bytes_again_is_no_effective_change(world, caplog):
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    s = _snap(world.path)
    _run(world, s, caplog)
    snap_bufs = [(r.dirs(), r.alphas()) for r in world.ranks]
    _run(world, s, caplog)
    for r, (dd, aa) in zip(world.ranks, snap_bufs):
        assert len(r.lines) == 1 and "no effective changes" in r.lines[0] and "changed=false" in r.lines[0]
        assert all(torch.equal(x, y) for x, y in zip(r.dirs(), dd))
        assert all(torch.equal(x, y) for x, y in zip(r.alphas(), aa))


def test_non_orthonormal_slot_set_is_refused_on_every_rank(world, caplog):
    """Slot 0 = set N, synthetic slots orthogonal to a nearby set T but not to N: refused, with max |D D^T - I| quoted."""
    caplog.set_level(logging.INFO)
    g = torch.Generator().manual_seed(11)
    files = []
    N = [torch.nn.functional.normalize(torch.randn(H, generator=g), dim=0) for _ in range(3)]
    T = [torch.nn.functional.normalize(N[i] + 0.8 * torch.randn(H, generator=g) / H ** 0.5, dim=0)
         for i in range(3)]
    syn = []
    for i in range(3):
        q = torch.linalg.qr(torch.stack([T[i], torch.randn(H, generator=g), torch.randn(H, generator=g)]).T)[0]
        syn.append((q[:, 1], q[:, 2]))  # orthogonal to T and to each other, not to N
    files.append(_save(world.tmp / "N.pt", {i: N[i] for i in range(3)}))
    files.append(_save(world.tmp / "s1.pt", {i: syn[i][0] for i in range(3)}))
    files.append(_save(world.tmp / "s2.pt", {i: syn[i][1] for i in range(3)}))
    _write(world.path, _cfg([{"path": f, "alpha": 1.0} for f in files]))
    d = _run(world, _snap(world.path), caplog)
    assert d.profiles[0][0] is False
    for r in world.ranks:
        assert all(not a.any() for a in r.alphas())
        assert len(r.lines) == 1 and re.search(r"max \|D D\^T - I\| = [0-9.]+e[-+]\d+ > 0\.001", r.lines[0])


# ---- race replay: a refused write, then a restore ----------------------------------------------------------------

def test_race_replay_legacy_watcher_splits_ranks(world, caplog):
    """Current per-rank watchers with phase-shifted polls: write X (refused), restore Y before 3 ranks poll."""
    caplog.set_level(logging.INFO)
    wt = _wt()
    y = _cfg([{"path": world.files[0], "alpha": 1.0}])
    x = _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": str(world.tmp / "absent.pt"), "alpha": 1.0}])
    early, late = [0, 1, 4, 5, 6], [2, 3, 7]
    per_rank: dict[int, list[str]] = {r: [] for r in range(N_RANKS)}

    def reload(r):
        caplog.clear()
        with world.ranks[r].active():
            wt._reload_config(world.path)
        per_rank[r] += [m.getMessage() for m in caplog.records if _WATCH.search(m.getMessage())]

    _write(world.path, x)
    for r in early:
        reload(r)
    _write(world.path, y)  # the guard's immediate restore
    for r in late:
        reload(r)
    for r in early:
        reload(r)
    for r in early:
        assert [("Failed" in m, "Reloaded" in m) for m in per_rank[r]] == [(True, False), (False, True)]
    for r in late:
        assert len(per_rank[r]) == 1 and "Reloaded config" in per_rank[r][0]


def test_race_replay_agreed_mode_ends_on_y_through_one_agreed_apply(world, caplog):
    caplog.set_level(logging.INFO)
    y = _cfg([{"path": world.files[0], "alpha": 1.0}])
    x = _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": str(world.tmp / "absent.pt"), "alpha": 1.0}])
    clock = [0.0]
    reader = _sy().ControlReader(path=world.path, clock=lambda: clock[0])
    first = reader.read_startup()  # the startup sync of Y, before ready
    assert first.forced
    _run(world, first, caplog)
    _write(world.path, x)
    clock[0] += 2.0
    (sx,) = reader.poll()
    _run(world, sx, caplog)
    reader.mark_consumed(sx)
    assert all(len(r.lines) == 1 and "Failed to parse config" in r.lines[0] for r in world.ranks)
    _write(world.path, y)  # restore within the same poll period
    clock[0] += 0.5
    assert reader.poll() == []
    clock[0] += 1.5
    (sy_,) = reader.poll()
    _run(world, sy_, caplog)
    reader.mark_consumed(sy_)
    ref = world.ranks[0].alphas()
    assert ref[0][0].tolist() == [1.0, 0.0, 0.0]
    for r in world.ranks:
        assert len(r.lines) == 1 and "Reloaded config" in r.lines[0] and f"sha={sy_.sha256[:16]}" in r.lines[0]
        assert all(torch.equal(a, b) for a, b in zip(r.alphas(), ref))


# ---- refusal and the restore path ------------------------------------------------------------------------------------

def test_refusal_keeps_last_config_and_a_restore_reapplies(world, caplog):
    caplog.set_level(logging.INFO)
    wt = _wt()
    good = _cfg([{"path": world.files[0], "alpha": 1.0}])
    _write(world.path, good)
    sg = _snap(world.path)
    _run(world, sg, caplog)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": "/nonexistent.pt", "alpha": 1.0}]))
    _run(world, _snap(world.path), caplog)
    for r in world.ranks:
        with r.active():
            assert wt._last_config == good
        assert all(not a.any() for a in r.alphas())
    _write(world.path, good)  # same bytes as the last applied snapshot: must re-apply, the alphas were zeroed
    _run(world, _snap(world.path), caplog)
    for r in world.ranks:
        assert r.alphas()[0][0].tolist() == [1.0, 0.0, 0.0]
        assert "Reloaded config" in r.lines[0] and "changed=true" in r.lines[0]


def test_disable_applies_on_every_rank(world, caplog):
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}], enabled=False))
    d = _run(world, _snap(world.path), caplog)
    assert d.global_error == "" and d.ranks_agree == N_RANKS
    assert all(not a.any() for r in world.ranks for a in r.alphas())


def test_unparseable_bytes_change_nothing_on_every_rank(world, caplog):
    caplog.set_level(logging.INFO)
    world.path.write_text("{not json")
    before = [r.alphas() for r in world.ranks]
    d = _run(world, _snap(world.path), caplog)
    assert d.global_error.startswith("JSONDecodeError")
    for r, b in zip(world.ranks, before):
        assert all(torch.equal(x, y) for x, y in zip(r.alphas(), b))
        assert len(r.lines) == 1 and "Failed to parse config" in r.lines[0]


# ---- agree(): pure --------------------------------------------------------------------------------------------

def test_agree_mixed_errors_refuse_every_profile():
    sy = _sy()
    vs = [sy.RankVerdict(r, "a" * 64, "", {0: (True, "", ["s"])}) for r in range(4)]
    vs[3] = sy.RankVerdict(3, "a" * 64, "OSError: boom", {})
    d = sy.agree(vs)
    ok, why = d.profiles[0]
    assert not ok and "rank-local errors: r3:OSError: boom" in why and "r3:missing" in why and d.ranks_agree == 3


def test_agree_is_order_independent():
    sy = _sy()
    vs = [sy.RankVerdict(r, "a" * 64, "", {0: (r != 2, "" if r != 2 else "bad", ["s"])}) for r in range(4)]
    assert sy.agree(vs) == sy.agree(list(reversed(vs)))


# ---- reader, stream ordering, layout, wiring --------------------------------------------------------------------

def test_reader_reoffers_until_consumed_and_supersedes(tmp_path):
    p = tmp_path / "c.json"
    clock = [0.0]
    rd = _sy().ControlReader(path=p, clock=lambda: clock[0])
    assert rd.read_startup() is None and rd.poll() == []  # no file
    _write(p, {"enabled": False})
    clock[0] += 2.0
    (a,) = rd.poll()
    assert not a.forced
    assert rd.poll() == []  # at most one offer per poll interval
    clock[0] += 2.0
    assert rd.poll() == [a]  # not consumed (recv skipped): offered again at the next interval
    _write(p, {"enabled": True})
    clock[0] += 0.5
    assert rd.poll() == []  # the stat runs every 2 s only
    clock[0] += 1.5
    (b,) = rd.poll()
    assert b.sha256 != a.sha256  # superseded before a was dispatched
    rd.mark_consumed(b)
    assert rd.poll() == []
    clock[0] += 2.0
    assert rd.poll() == []  # unchanged file: nothing


def test_reader_startup_snapshot_counts_as_consumed(tmp_path):
    p = tmp_path / "c.json"
    _write(p, {"enabled": False})
    clock = [0.0]
    rd = _sy().ControlReader(path=p, clock=lambda: clock[0])
    s0 = rd.read_startup()
    assert s0.forced and s0.data == p.read_bytes()
    clock[0] += 2.0
    assert rd.poll() == []


def test_reader_detects_inode_change_with_equal_mtime_and_size(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"a": 1}')
    st = p.stat()
    clock = [0.0]
    rd = _sy().ControlReader(path=p, clock=lambda: clock[0])
    rd.read_startup()
    tmp = tmp_path / "c.tmp"
    tmp.write_text('{"a": 2}')  # same size; tmp+mv, as atomic file writers do
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, p)
    assert p.stat().st_mtime_ns == st.st_mtime_ns and p.stat().st_size == st.st_size
    clock[0] += 2.0
    (s1,) = rd.poll()
    assert json.loads(s1.data) == {"a": 2}


def test_reader_rehash_catches_same_inode_mtime_and_size(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"a": 1}')
    st = p.stat()
    clock = [0.0]
    rd = _sy().ControlReader(path=p, clock=lambda: clock[0])
    rd.read_startup()
    with open(p, "r+") as f:  # in place: inode, size and (restored) mtime all unchanged
        f.write('{"a": 3}')
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_size) == (st.st_ino, st.st_mtime_ns, st.st_size)
    clock[0] += 2.0
    (s1,) = rd.poll()
    assert json.loads(s1.data) == {"a": 3}


def test_writes_are_issued_inside_the_stream_context(world, monkeypatch):
    wt, sy = _wt(), _sy()
    state = {"inside": False, "seen": []}

    @contextlib.contextmanager
    def ctx():
        state["inside"] = True
        yield
        state["inside"] = False

    real = wt.apply_agreed

    def spy(*a, **k):
        state["seen"].append(state["inside"])
        return real(*a, **k)

    monkeypatch.setattr(wt, "apply_agreed", spy)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    r = world.ranks[0]
    synced = []
    r.sync = sy.InterventionSync(rank=0, all_gather=lambda v: [v], stream_ctx=ctx,
                                 stream_sync=lambda: synced.append(state["inside"]), reader=None)
    with r.active():
        r.sync.handle(_snap(world.path))
    assert state["seen"] == [True]
    assert synced == [True]  # the forward stream is synchronised after the writes, before the line


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream ordering needs a GPU")
def test_writes_land_on_the_given_cuda_stream(world):
    s = torch.cuda.Stream()
    for lyr in world.ranks[0].layers:
        lyr._pre_attn_dirs_p = lyr._pre_attn_dirs_p.cuda()
        lyr._pre_attn_alphas_p = lyr._pre_attn_alphas_p.cuda()
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}]))
    r = world.ranks[0]
    r.sync = _sy().InterventionSync(rank=0, all_gather=lambda v: [v], stream_ctx=lambda: torch.cuda.stream(s),
                                    stream_sync=s.synchronize, reader=None)
    with torch.cuda.stream(s):
        torch.cuda._sleep(50_000_000)  # an in-flight "forward" on the forward stream
    with r.active():
        r.sync.handle(_snap(world.path))
    s.synchronize()
    assert r.alphas()[0][0].tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("kw,want", [
    (dict(attn_dp_enabled=True, local_control_broadcast=False, pp_size=1), "DP attention"),
    (dict(attn_dp_enabled=False, local_control_broadcast=True, pp_size=1), "local control broadcast"),
    (dict(attn_dp_enabled=False, local_control_broadcast=False, pp_size=2), "pp_size=2"),
])
def test_layout_refusals(kw, want):
    with pytest.raises(_MODS["config"].InterventionRuntimeError, match=want):
        _sy().check_layout(**kw)


def test_maybe_create_single_rank_end_to_end(world, caplog):
    caplog.set_level(logging.INFO)
    r = world.ranks[0]
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[2], "alpha": 4.0}]))
    with r.active():
        sync = _sy().maybe_create(tp_rank=0, tp_size=1, tp_cpu_group=None, tp_src_rank=0,
                                  forward_stream_ctx=contextlib.nullcontext,
                                  forward_stream_sync=lambda: None, forward_ct=lambda: 41,
                                  attn_dp_enabled=False, local_control_broadcast=False, pp_size=1)
        caplog.clear()
        sync.startup_sync()  # tp_size 1: identity broadcast and gather, still one agreed apply
        assert sync.poll() == []
    assert r.alphas()[0][0].tolist() == [1.0, 4.0, 0.0]
    lines = [m.getMessage() for m in caplog.records if _WATCH.search(m.getMessage())]
    assert len(lines) == 1 and "Reloaded config" in lines[0] and "ranks_agree=1/1" in lines[0]
    assert "first_forward=42 startup" in lines[0]
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 2.0}]))
    with r.active():
        sync._reader._next_check = float("-inf")
        (s,) = sync.poll()
        sync.handle(s)
        assert sync.poll() == []  # consumed
    assert r.alphas()[0][0].tolist() == [2.0, 0.0, 0.0]


def test_rank1_server_keeps_the_per_rank_watcher_thread(tmp_path):
    wt, br = _wt(), _MODS["buffer_registry"]
    d = _orth(1, seed=5)
    f = _save(tmp_path / "d.pt", {i: d[i][0] for i in range(3)})
    p = tmp_path / "intervention_control.json"
    p.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2],
                             "pre_attn_intervention": {"enabled": True, "direction_path": f, "alpha": 1.0}}))
    model = _make_mock_model(types.SimpleNamespace(hidden_size=H, n_routed_experts=8), n_layers=3)
    br.register_intervention_buffers(model, control_path=p)
    wt.start_watcher(model, config_path=p)
    try:
        assert not wt.agreed_mode() and wt._watcher_thread is not None and wt._watcher_thread.is_alive()
        assert _sy().maybe_create(tp_rank=0, tp_size=1, tp_cpu_group=None, tp_src_rank=0,
                                  forward_stream_ctx=contextlib.nullcontext,
                                  forward_stream_sync=lambda: None, forward_ct=lambda: 0,
                                  attn_dp_enabled=False,
                                  local_control_broadcast=False, pp_size=1) is None
    finally:
        wt.stop_watcher()


def test_an_apply_error_on_one_rank_is_fatal_on_every_rank(world, caplog, monkeypatch):
    """Rank 3's apply raises after all 8 agreed. The second gather makes every rank raise the
    same InterventionRuntimeError (server down); no rank logs a confirmation line."""
    caplog.set_level(logging.INFO)
    wt = _wt()
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}]))
    _run(world, _snap(world.path), caplog)
    real = wt.apply_agreed
    victim = world.ranks[3].model

    def flaky(*a, **k):
        if wt._model is victim:
            raise RuntimeError("injected apply failure")
        return real(*a, **k)

    monkeypatch.setattr(wt, "apply_agreed", flaky)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 2.0}]))
    _run(world, _snap(world.path), caplog, raises=True)
    msgs = {str(r.exc) for r in world.ranks}
    assert all(r.exc is not None for r in world.ranks) and len(msgs) == 1
    assert "r3: RuntimeError: injected apply failure" in msgs.pop()
    assert all(not any("Reloaded config" in m for m in r.lines) for r in world.ranks)


def test_a_section_file_changed_during_the_apply_is_fatal_on_every_rank(world, caplog, monkeypatch):
    """A non-pre_attn section file replaced between validation and apply on rank 6 only."""
    caplog.set_level(logging.INFO)
    wt = _wt()
    g = _save(world.tmp / "gate.pt", {i: torch.zeros(8) for i in range(3)})
    cfg = _cfg([{"path": world.files[0], "alpha": 1.0}])
    cfg["gate_offset"] = {"enabled": True, "directions": [{"path": g, "alpha": 0.0}]}
    _write(world.path, cfg)
    real = wt.section_file_shas
    calls = {"n": 0}

    def drifting(c):
        out = real(c)
        if wt._model is world.ranks[6].model:
            calls["n"] += 1
            if calls["n"] == 2:  # the post-apply re-hash on rank 6
                return {p: [x.rsplit(":", 1)[0] + ":" + "0" * 64 for x in v] for p, v in out.items()}
        return out

    monkeypatch.setattr(wt, "section_file_shas", drifting)
    _run(world, _snap(world.path), caplog, raises=True)
    msgs = {str(r.exc) for r in world.ranks}
    assert all(r.exc is not None for r in world.ranks) and len(msgs) == 1
    assert "section files changed during the apply on ranks [6]" in msgs.pop()


def test_section_file_differing_across_ranks_refuses_everywhere(world, caplog):
    caplog.set_level(logging.INFO)
    g = _save(world.tmp / "gate.pt", {i: torch.zeros(8) for i in range(3)})
    cfg = _cfg([{"path": world.files[0], "alpha": 1.0}])
    cfg["gate_offset"] = {"enabled": True, "directions": [{"path": g, "alpha": 0.0}]}
    _write(world.path, cfg)

    def on_rank_2(rank):
        return _file_swapped(g, {i: torch.ones(8) for i in range(3)}) if rank == 2 else contextlib.nullcontext()

    d = _run(world, _snap(world.path), caplog, before_verdict=on_rank_2)
    ok, why = d.profiles[0]
    assert not ok and "differ=[2]" in why
    assert all(len(r.lines) == 1 and "Failed to parse config" in r.lines[0] for r in world.ranks)


def test_in_place_direction_rewrite_is_reapplied_on_a_control_touch(world, caplog):
    """Same control bytes, but a direction file rewritten at the same path: re-applied, not skipped."""
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}]))
    _run(world, _snap(world.path), caplog)
    alt = _orth(1, seed=77)
    _save(Path(world.files[0]), {i: alt[i][0] for i in range(3)})
    world.path.touch()
    _run(world, _snap(world.path), caplog)
    for r in world.ranks:
        assert len(r.lines) == 1 and "Reloaded config" in r.lines[0] and "changed=true" in r.lines[0]
        assert torch.allclose(r.dirs()[1][0, 0], alt[1][0], atol=1e-6)


def test_duplicate_snapshot_dispatch_is_dropped_on_every_rank(world, caplog):
    """The same snapshot dispatched twice (re-offer after a skipped recv) runs no second gather or line."""
    caplog.set_level(logging.INFO)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}]))
    s = _snap(world.path)
    for r in world.ranks:
        r.sync = _sy().InterventionSync(rank=r.rank, all_gather=lambda v: [v], stream_ctx=contextlib.nullcontext,
                                        stream_sync=lambda: None, reader=None)
    r = world.ranks[0]
    with r.active():
        caplog.clear()
        r.sync.handle(s)
        r.sync.handle(s)
    lines = [m.getMessage() for m in caplog.records if _WATCH.search(m.getMessage())]
    assert len(lines) == 1


def test_reader_survives_a_transient_read_error(tmp_path, monkeypatch, caplog):
    """An OSError other than FileNotFoundError is logged and retried, never raised into the scheduler."""
    p = tmp_path / "c.json"
    p.write_text("{}")
    clock = [0.0]
    rd = _sy().ControlReader(path=p, clock=lambda: clock[0])
    real_open = open

    def broken(*a, **k):
        if a and str(a[0]) == str(p):
            raise PermissionError("injected")
        return real_open(*a, **k)

    monkeypatch.setattr("builtins.open", broken)
    assert rd.poll() == [] and "control read failed" in caplog.text
    monkeypatch.setattr("builtins.open", real_open)
    clock[0] += 2.0
    assert len(rd.poll()) == 1


@pytest.mark.parametrize("bad", ["refused", "unparseable"])
def test_startup_refusal_raises_on_every_rank_before_ready(world, caplog, bad):
    caplog.set_level(logging.INFO)
    sy = _sy()
    if bad == "refused":
        _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": "/nonexistent.pt", "alpha": 1.0}]))
    else:
        world.path.write_text("{not json")
    snap = sy.ControlReader(path=world.path).read_startup()
    assert snap.forced
    _run(world, snap, caplog, raises=True)
    for r in world.ranks:
        assert r.exc is not None and "startup control refused on every rank" in str(r.exc)


def test_startup_sync_refusal_raises_through_startup_sync(world):
    """The single-rank wiring: maybe_create + startup_sync raise, so Scheduler __init__ never reports ready."""
    r = world.ranks[0]
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": "/nonexistent.pt", "alpha": 1.0}]))
    with r.active():
        sync = _sy().maybe_create(tp_rank=0, tp_size=1, tp_cpu_group=None, tp_src_rank=0,
                                  forward_stream_ctx=contextlib.nullcontext,
                                  forward_stream_sync=lambda: None, forward_ct=lambda: 0,
                                  attn_dp_enabled=False, local_control_broadcast=False, pp_size=1)
        with pytest.raises(_MODS["config"].InterventionRuntimeError, match="startup control refused"):
            sync.startup_sync()


# ---- no hang on a one-rank exception, startup agreement, identical first forward --------------------

def test_one_rank_raising_still_reaches_the_gather_and_refuses_everywhere(world, monkeypatch):
    """8 real threads with a barrier all_gather: rank 3's validation raises; nobody may hang in the collective."""
    import threading

    wt, sy = _wt(), _sy()
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    snap = _snap(world.path)
    me = threading.local()
    real_validate = wt.validate_pre_attn

    def validate(cfg):
        if me.rank == 3:
            raise OSError("injected read error on rank 3")
        return real_validate(cfg)

    monkeypatch.setattr(wt, "validate_pre_attn", validate)
    barrier = threading.Barrier(N_RANKS, timeout=20)
    slots: list = [None] * N_RANKS
    results: dict = {}

    def gather(v):
        slots[v.rank] = v
        barrier.wait()
        return list(slots)

    # One shared model (the validate phase is read-only); the apply phase runs under the watcher lock.
    def worker(r):
        me.rank = r
        verdict, cfg, vals = sy.local_verdict(snap, rank=r)
        results[r] = sy.agree(gather(verdict))

    with world.ranks[0].active():
        ts = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(N_RANKS)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30)
    assert all(not t.is_alive() for t in ts), "a rank is stuck in the gather"
    assert len(results) == N_RANKS and all(d == results[0] for d in results.values())
    ok, why = results[0].profiles[0]
    assert not ok and "r3:OSError: injected read error on rank 3" in why and "r3:missing" in why


def test_startup_sync_replaces_split_startup_reads(world, caplog):
    """Ranks whose startup reads differed (rank 5 loaded other alphas) converge on rank 0's bytes before ready."""
    caplog.set_level(logging.INFO)
    for lyr in world.ranks[5].layers:
        lyr._pre_attn_alphas_p[0].fill_(9.0)
    reader = _sy().ControlReader(path=world.path)
    snap0 = reader.read_startup()  # rank 0's bytes; broadcast to all ranks during init
    _run(world, snap0, caplog)
    ref = world.ranks[0].alphas()
    assert ref[0][0].tolist() == [1.0, 0.0, 0.0]
    for r in world.ranks:
        assert all(torch.equal(a, b) for a, b in zip(r.alphas(), ref)), r.rank
        assert len(r.lines) == 1 and "startup" in r.lines[0] and "ranks_agree=8/8" in r.lines[0]


def test_first_forward_is_logged_and_identical_on_every_rank(world, caplog):
    caplog.set_level(logging.INFO)
    for r in world.ranks:
        r.sync = _sync(r.rank, forward_ct=lambda: 1234)
    _write(world.path, _cfg([{"path": world.files[0], "alpha": 1.0}, {"path": world.files[1], "alpha": 2.0}]))
    _run(world, _snap(world.path), caplog)
    _write(world.path, _cfg([{"path": "/nonexistent.pt", "alpha": 1.0}]))
    _run(world, _snap(world.path), caplog)  # the refusal line carries it too
    for r in world.ranks:
        assert len(r.lines) == 1 and "first_forward=1235" in r.lines[0] and "Failed to parse config" in r.lines[0]


# ---- BUG-269 follow-up: the startup sync re-derives every section, not only pre_attn ---------------------------

def _all_buffers(rank):
    """Every intervention table on the rank's model, by qualified name (scratch buffers excluded)."""
    out = {}
    for mname, mod in rank.model.named_modules():
        items = list(vars(mod).items()) + list(mod.named_buffers(recurse=False))
        for k, v in items:
            if k.startswith("_") and k.endswith("_p") and isinstance(v, torch.Tensor):
                out[f"{mname}.{k}"] = v.clone()
    assert out, "no intervention tables found"
    return out


def test_startup_sync_rederives_every_section_from_the_agreed_bytes(tmp_path, caplog):
    """Rank 5 registered from X but took Y as its diff base (a write between its two init reads). After the
    startup sync on Y, all 8 ranks are bit-identical in every intervention table; a section enabled in X and
    disabled in Y is zeroed everywhere."""
    caplog.set_level(logging.INFO)
    Ds = _orth(3, seed=3)
    f0 = _save(tmp_path / "d0.pt", {i: Ds[i][0] for i in range(3)})
    g = torch.Generator().manual_seed(21)
    g1 = _save(tmp_path / "g1.pt", {i: torch.randn(8, generator=g) for i in range(3)})
    g2 = _save(tmp_path / "g2.pt", {i: torch.randn(8, generator=g) for i in range(3)})
    r1 = _save(tmp_path / "r1.pt", {i: torch.randn(H, generator=g) for i in range(3)})

    def cfg(gate_path, gate_alpha, residual_on):
        c = _cfg([{"path": f0, "alpha": 1.0}])
        c["gate_offset"] = {"enabled": True, "directions": [{"path": gate_path, "alpha": gate_alpha}]}
        c["residual_direction"] = {"enabled": residual_on, "directions": [{"path": r1, "alpha": 0.5}]}
        return c

    x, y = tmp_path / "x.json", tmp_path / "intervention_control.json"
    _write(x, cfg(g1, 1.0, True))
    _write(y, cfg(g2, 2.0, False))
    ranks = [Rank(r, y, reg_path=x if r == 5 else None) for r in range(N_RANKS)]
    world = types.SimpleNamespace(path=y, ranks=ranks)
    before = [_all_buffers(r) for r in ranks]
    assert set(before[5]) == set(before[0])
    assert any(not torch.equal(before[5][k], before[0][k]) for k in before[0]), "scenario: rank 5 must start split"
    snap = _sy().ControlReader(path=y).read_startup()
    _run(world, snap, caplog)
    after = [_all_buffers(r) for r in ranks]
    for r in range(N_RANKS):
        bad = [k for k in after[0] if not torch.equal(after[r][k], after[0][k])]
        assert not bad, (r, bad[:5])
    res = [v for k, v in after[0].items() if k.endswith("._residual_alphas_p")]
    assert res and all(not v.any() for v in res)  # enabled in X, disabled in Y: zeroed on every rank
    gates = [v for k, v in after[0].items() if k.endswith("._gate_offset_alphas_p")]
    assert gates and all(v[0, 0].item() == 2.0 for v in gates)  # Y's gate alpha on every rank
    assert all(len(r.lines) == 1 and "Reloaded config" in r.lines[0] and "startup" in r.lines[0] for r in ranks)


def test_scheduler_module_does_not_import_the_capture_package():
    """scheduler.py must not import sglang.srt.capture at module level (it is imported lazily on agreed mode)."""
    import ast

    src = (REPO / "python" / "sglang" / "srt" / "managers" / "scheduler.py").read_text()
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [n.module or "" for n in top if isinstance(n, ast.ImportFrom)] + \
            [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in names if m.startswith("sglang.srt.capture")], names
