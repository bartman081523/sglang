"""One intervention control snapshot, validated on every TP rank and applied all-or-none (BUG-269).

TP rank 0's scheduler is the only reader of the control file. It hands the bytes to the existing request
broadcast as an ``InterventionControlSnapshot``, so every rank dispatches the same snapshot in the same scheduler
iteration. Each rank validates it locally (no state change). The ranks then all_gather their verdicts, and they
apply only if every rank accepted it with identical control and file sha256s. Otherwise every rank refuses, with
the same reason. Buffer writes run on the forward stream, which is then synchronised before the confirmation line,
so they land after the in-flight forward and before the next one in both overlap modes. A second all_gather
confirms the apply on every rank; any rank's apply error or changed file makes every rank raise (server down).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, ContextManager, NamedTuple

from sglang.srt.capture import intervention_watcher as watcher
from sglang.srt.capture.control_snapshot import InterventionControlSnapshot
from sglang.srt.capture.config import InterventionRuntimeError

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 2.0  # same cadence as the legacy per-rank watcher


class RankVerdict(NamedTuple):
    rank: int
    control_sha: str
    # "" when the bytes parsed and validated; otherwise the error, and ``profiles`` is empty.
    error: str
    # {profile: (ok, reason, file sha256s)}: pre_attn direction files in entry order, then the files the
    # non-pre_attn sections name ("<section>:<path>:<sha>").
    profiles: dict[int, tuple[bool, str, list[str]]]


class ApplyOutcome(NamedTuple):
    rank: int
    error: str  # "" if the apply and the stream sync succeeded
    # Non-pre_attn section files re-hashed after the apply: {profile: ["<section>:<path>:<sha>", ...]}
    section_files: dict[int, list[str]]


class Agreement(NamedTuple):
    # Set when every rank failed to parse/validate the snapshot as a whole: nothing is applied or zeroed.
    global_error: str
    # {profile: (ok, reason)}; ok only if every rank accepted it with the same shas.
    profiles: dict[int, tuple[bool, str]]
    ranks_agree: int
    n_ranks: int


def check_layout(*, attn_dp_enabled: bool, local_control_broadcast: bool, pp_size: int) -> None:
    """The snapshot must ride the plain tp_group request broadcast; refuse layouts where it would not."""
    errors = []
    if attn_dp_enabled:
        errors.append("DP attention (control requests are not broadcast over the full tp_group)")
    if local_control_broadcast:
        errors.append("dp-attention local control broadcast / EP scale joiner")
    if pp_size > 1:
        errors.append(f"pp_size={pp_size}")
    if errors:
        raise InterventionRuntimeError(
            "[intervention] rank-k agreed control sync does not support: " + "; ".join(errors))


class ControlReader:
    """TP rank 0 only. Every ``poll_interval_s`` it stats and re-hashes the control file and records a new snapshot
    when (st_ino, st_mtime_ns, st_size) or the sha256 changed. A new snapshot is offered at once; while it stays
    unconsumed (skipped recv), it is re-offered once per poll interval, so it is delayed but never dropped.
    Duplicates that do get dispatched are dropped by ``InterventionSync.handle`` on every rank alike."""

    def __init__(self, *, path: Path, poll_interval_s: float = POLL_INTERVAL_S,
                 clock: Callable[[], float] = time.monotonic):
        self._path = path
        self._poll_interval_s = poll_interval_s
        self._clock = clock
        self._next_check = float("-inf")
        self._offered: tuple[tuple[int, int, int], str] | None = None
        self._outstanding: InterventionControlSnapshot | None = None

    def _read(self, *, forced: bool) -> tuple[tuple[int, int, int], InterventionControlSnapshot] | None:
        try:
            with open(self._path, "rb") as f:
                st = os.fstat(f.fileno())
                data = f.read()
        except FileNotFoundError:
            return None
        except OSError as e:  # transient (EIO, EACCES during a replace): keep serving, retry at the next poll
            logger.warning("[intervention] control read failed, retrying in %.0fs: %s", self._poll_interval_s, e)
            return None
        snap = InterventionControlSnapshot(data=data, sha256=hashlib.sha256(data).hexdigest(),
                                           mtime_ns=st.st_mtime_ns, forced=forced)
        return (st.st_ino, st.st_mtime_ns, st.st_size), snap

    def read_startup(self) -> InterventionControlSnapshot | None:
        """The startup snapshot (applied synchronously before ready); it counts as offered and consumed."""
        got = self._read(forced=True)
        if got is None:
            return None
        key, snap = got
        self._offered = (key, snap.sha256)
        self._next_check = self._clock() + self._poll_interval_s
        return snap

    def poll(self) -> list[InterventionControlSnapshot]:
        now = self._clock()
        if now < self._next_check:
            return []
        self._next_check = now + self._poll_interval_s
        got = self._read(forced=False)
        if got is not None:
            key, snap = got
            if self._offered is None or key != self._offered[0] or snap.sha256 != self._offered[1]:
                self._offered = (key, snap.sha256)
                self._outstanding = snap
        return [self._outstanding] if self._outstanding is not None else []

    def mark_consumed(self, snap: InterventionControlSnapshot) -> None:
        if self._outstanding is not None and self._outstanding.sha256 == snap.sha256 \
                and self._outstanding.mtime_ns == snap.mtime_ns:
            self._outstanding = None


def local_verdict(snap: InterventionControlSnapshot, *, rank: int) -> tuple[RankVerdict, dict[str, Any] | None, dict]:
    """(verdict, parsed config, {profile: pre_attn vals}) for this rank; changes no state."""
    sha = hashlib.sha256(snap.data).hexdigest()
    if sha != snap.sha256:
        return RankVerdict(rank, sha, f"snapshot bytes do not match their sha256 ({snap.sha256[:16]})", {}), None, {}
    try:
        cfg = json.loads(snap.data.decode("utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"top level is {type(cfg).__name__}, not an object")
        checked = watcher.validate_pre_attn(cfg)
        files = watcher.section_file_shas(cfg)
    except Exception as e:  # no rank may skip the gather: every error becomes this rank's verdict
        return RankVerdict(rank, sha, f"{type(e).__name__}: {e}", {}), None, {}
    profiles = {p: (ok, why, [*shas, *files.get(p, [])]) for p, (ok, why, _vals, shas) in checked.items()}
    vals = {p: v for p, (ok, _why, v, _shas) in checked.items() if ok}
    return RankVerdict(rank, sha, "", profiles), cfg, vals


def agree(verdicts: list[RankVerdict]) -> Agreement:
    """Pure: combine every rank's verdict into one decision that every rank computes identically."""
    vs = sorted(verdicts, key=lambda v: v.rank)
    n = len(vs)
    errors = {v.error for v in vs if v.error}
    if errors and all(v.error for v in vs) and len(errors) == 1:
        return Agreement(next(iter(errors)), {}, 0, n)
    ref = vs[0]
    common: list[str] = []
    if len({v.control_sha for v in vs}) > 1:
        common.append("control sha differs across ranks: "
                      + ",".join(f"r{v.rank}:{v.control_sha[:16]}" for v in vs))
    if errors:
        common.append("rank-local errors: " + ",".join(f"r{v.rank}:{v.error}" for v in vs if v.error))
    profile_ids = sorted({p for v in vs for p in v.profiles})
    if common and not profile_ids:
        # The ranks disagree and no profile validated anywhere: refuse as a whole, nothing applied or zeroed.
        return Agreement("REFUSED (" + "; ".join(common) + ")", {}, 0, n)
    out: dict[int, tuple[bool, str]] = {}
    for p in profile_ids:
        entries = [(v.rank, v.profiles.get(p)) for v in vs]
        ref_shas = None if ref.profiles.get(p) is None else ref.profiles[p][2]
        bad = [r for r, e in entries if e is None or not e[0] or e[2] != ref_shas]
        if not common and not bad:
            out[p] = (True, "")
            continue
        vector = ",".join(
            f"r{r}:{'missing' if e is None else ('ok' if e[0] else 'refused')}" for r, e in entries)
        parts = list(common)
        if any(e is not None and e[0] and e[2] != ref_shas for _r, e in entries):
            parts.append("direction-file sha256s differ across ranks")
        parts.extend(sorted({e[1] for _r, e in entries if e is not None and not e[0]}))
        out[p] = (False, f"{'; '.join(parts)}; verdicts={vector} differ={bad}")
    good = [v for v in vs
            if not v.error and v.control_sha == ref.control_sha
            and all(v.profiles.get(p) is not None and v.profiles[p][0]
                    and v.profiles[p][2] == (ref.profiles[p][2] if p in ref.profiles else None)
                    for p in profile_ids)]
    return Agreement("", out, len(good), n)


class InterventionSync:
    """Per-rank driver. The scheduler calls ``startup_sync`` once during init (before ready), then ``poll`` every
    iteration (TP rank 0 offers snapshots into the request broadcast) and ``handle`` on every rank per snapshot."""

    snapshot_type = InterventionControlSnapshot  # the request type the scheduler's dispatcher routes to ``handle``

    def __init__(self, *, rank: int, all_gather: Callable[[Any], list[Any]],
                 stream_ctx: Callable[[], ContextManager], stream_sync: Callable[[], None],
                 reader: ControlReader | None, forward_ct: Callable[[], int] = lambda: 0,
                 broadcast: Callable[[Any], Any] | None = None):
        self._rank = rank
        self._all_gather = all_gather
        self._stream_ctx = stream_ctx
        self._stream_sync = stream_sync
        self._reader = reader
        self._forward_ct = forward_ct
        self._broadcast = broadcast if broadcast is not None else (lambda obj: obj)
        # (control sha, per-profile file shas) of the last applied snapshot; None after a refusal.
        self._applied_key: tuple | None = None
        self._last_handled: tuple[str, int] | None = None
        self._pending: tuple | None = None
        self._finishing: tuple | None = None

    def startup_sync(self) -> None:
        """Every rank read the control on its own at startup; replace that with one agreed apply of rank 0's bytes
        before the scheduler serves, so no request forward can run on split startup values. A startup refusal or
        parse failure raises InterventionRuntimeError on every rank (identical decision), so the server never
        reports ready."""
        snap = self._reader.read_startup() if self._reader is not None else None
        snap = self._broadcast(snap)
        if snap is not None:
            self.handle(snap)

    def poll(self) -> list[InterventionControlSnapshot]:
        return self._reader.poll() if self._reader is not None else []

    def handle(self, snap: InterventionControlSnapshot) -> None:
        # Every rank dispatches the same snapshot sequence, so this duplicate drop is identical on all ranks.
        if (snap.sha256, snap.mtime_ns) == self._last_handled:
            return
        self._last_handled = (snap.sha256, snap.mtime_ns)
        outcome = self.write(snap, self._all_gather(self.verdict(snap)))
        if outcome is not None:
            self.finish(self._all_gather(outcome))
        if self._reader is not None:
            self._reader.mark_consumed(snap)

    # The three phases of ``handle``, separated by the two all_gathers (also driven one by one in the tests).

    def verdict(self, snap: InterventionControlSnapshot) -> RankVerdict:
        """Phase 1, no state change: this rank's verdict on the snapshot."""
        v, cfg, vals = local_verdict(snap, rank=self._rank)
        self._pending = (snap, v, cfg, vals)
        return v

    def write(self, snap: InterventionControlSnapshot, verdicts: list[RankVerdict]) -> ApplyOutcome | None:
        """Phase 2: decide from every rank's verdict and write; None when nothing is written on any rank."""
        _snap, verdict, cfg, vals = self._pending
        decision = agree(verdicts)
        # Every rank dispatches the snapshot in the same scheduler iteration, before that iteration's run_batch, and
        # waits for its writes on forward_stream: the next forward launched (forward_ct + 1) is the first one under
        # the outcome on every rank. forward_ct is lockstep across TP ranks.
        tag = (f" sha={snap.sha256[:16]} ranks_agree={decision.ranks_agree}/{decision.n_ranks}"
               f" first_forward={self._forward_ct() + 1}{' startup' if snap.forced else ''}")
        self._pending = None
        if decision.global_error:
            logger.warning("[intervention] Failed to parse config: %s changed=false%s", decision.global_error, tag)
            if snap.forced:
                raise InterventionRuntimeError(f"[intervention] startup control refused on every rank: "
                                               f"{decision.global_error}{tag}")
            return None
        refused = any(not ok for ok, _ in decision.profiles.values())
        key = (snap.sha256, tuple(sorted((p, tuple(e[2])) for p, e in verdict.profiles.items())))
        if not refused and key == self._applied_key:
            watcher.log_changes([], f" changed=false{tag}")
            return None
        agreed = {p: (True, vals[p]) if ok else (False, why) for p, (ok, why) in decision.profiles.items()}
        error, changes = "", []
        with self._stream_ctx():
            try:
                changes = watcher.apply_agreed(cfg, agreed, fresh=snap.forced)
                self._stream_sync()
            except Exception as e:
                logger.exception("[intervention] apply of an agreed snapshot failed on this rank")
                error = f"r{self._rank}: {type(e).__name__}: {e}"
        post = {} if error or refused else watcher.section_file_shas(cfg)
        self._finishing = (snap, verdict, refused, key, changes, tag)
        return ApplyOutcome(self._rank, error, post)

    def finish(self, outcomes: list[ApplyOutcome]) -> None:
        """Phase 3: any rank's apply error, or a section file that changed between validation and apply, is fatal
        on every rank with one shared reason (no local repair can keep the ranks equal); else confirm and log."""
        snap, verdict, refused, key, changes, tag = self._finishing
        self._finishing = None
        outcomes = sorted(outcomes, key=lambda o: o.rank)
        problems = [o.error for o in outcomes if o.error]
        if not refused:
            agreed_files = {p: [x for x in e[2] if ":" in x] for p, e in verdict.profiles.items()}
            changed = [o.rank for o in outcomes if not o.error and o.section_files != agreed_files]
            if changed:
                problems.append(f"section files changed during the apply on ranks {changed}")
        if problems:
            raise InterventionRuntimeError(
                f"[intervention] apply of an agreed snapshot failed: {'; '.join(problems)}{tag}")
        self._applied_key = None if refused else key
        # Logged only after every rank confirmed its writes landed; the guard reads it as the confirmation.
        watcher.log_changes(changes, f" changed={'false' if refused else 'true'}{tag}")
        if snap.forced and refused:
            raise InterventionRuntimeError(f"[intervention] startup control refused on every rank{tag}")


def maybe_create(*, tp_rank: int, tp_size: int, tp_cpu_group: Any, tp_src_rank: int,
                 forward_stream_ctx: Callable[[], ContextManager], forward_stream_sync: Callable[[], None],
                 forward_ct: Callable[[], int],
                 attn_dp_enabled: bool, local_control_broadcast: bool, pp_size: int) -> InterventionSync | None:
    """An InterventionSync when this process's watcher is in agreed mode (rank-k registered), else None. With
    tp_size 1 the gather and the broadcast are the identity (the request broadcast is skipped there too)."""
    if not watcher.agreed_mode():
        return None
    check_layout(attn_dp_enabled=attn_dp_enabled, local_control_broadcast=local_control_broadcast,
                 pp_size=pp_size)

    def _gather(v: Any) -> list[Any]:
        if tp_size == 1:
            return [v]
        import torch.distributed as dist

        out: list[Any] = [None] * tp_size
        dist.all_gather_object(out, v, group=tp_cpu_group)
        return out

    def _broadcast(obj: Any) -> Any:
        if tp_size == 1:
            return obj
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=tp_src_rank, group=tp_cpu_group)
        return box[0]

    reader = ControlReader(path=watcher.control_path()) if tp_rank == 0 else None
    return InterventionSync(rank=tp_rank, all_gather=_gather, stream_ctx=forward_stream_ctx,
                            stream_sync=forward_stream_sync, reader=reader, forward_ct=forward_ct,
                            broadcast=_broadcast)
