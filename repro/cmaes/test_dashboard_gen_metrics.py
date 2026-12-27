"""CPU test for the BUG-428 dashboard refill in preattn_cmaes.py (synthetic checkpoints, no server).
Run from repro/cmaes: python test_dashboard_gen_metrics.py"""
import base64
import json
import sys
import tempfile
from pathlib import Path

import cma
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preattn_cmaes as pc  # noqa: E402


def _ckpt(d: Path, gen: int, es, best, sols, other_gen_sols=()):
    # Real checkpoints carry the whole trajectory: entries of earlier generations sit next to this one's.
    traj = [{"generation": gen - 1, "alphas": list(s)} for s in other_gen_sols]
    traj += [{"generation": gen, "alphas": list(s)} for s in sols]
    raw = {"generation": gen, "cma_state": base64.b64encode(es.pickle_dumps()).decode("ascii"),
           "best_params": list(best), "trajectory": traj}
    (d / f"checkpoint_gen_{gen:04d}.json").write_text(json.dumps(raw))


def main() -> int:
    fails = 0
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        es = cma.CMAEvolutionStrategy([1.0, 1.0, 1.0], 0.5, {"seed": 1, "verbose": -9})
        for _ in range(8):   # move sigma off sigma0 and the condition number off 1
            xs = es.ask()
            es.tell(xs, [float(x[0] ** 2 + 100.0 * x[1] ** 2 + x[2] ** 2) for x in xs])
        best = np.array([1.0, 2.0, 3.0])
        sols = [np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])]
        other = [np.array([-1.0, 0.5, 0.0]), np.array([0.0, -2.0, 1.0])]   # generation 0 entries, different alphas
        _ckpt(d, 1, es, best, sols, other_gen_sols=other)
        (d / "checkpoint_gen_0002.json").write_text("{not json")   # skipped, never raises
        gm = pc.dashboard_gen_metrics(d)

        def cos(v):
            return float(np.dot(best, v) / (np.linalg.norm(best) * np.linalg.norm(v)))
        exp_cos = round(float(np.mean([cos(v) for v in sols])), 4)
        all_cos = round(float(np.mean([cos(v) for v in sols + other])), 4)
        checks = [
            ("only the readable generation is returned", sorted(gm) == [1]),
            ("sigma from the CMA-ES state", gm[1]["sigma"] == round(float(es.sigma), 4)),
            ("condition number from the CMA-ES state", gm[1]["condition_number"] == round(float(es.condition_number), 2)),
            ("the test separates the two means", exp_cos != all_cos),
            ("the CMA-ES state is not the initial one", round(float(es.sigma), 4) != 0.5 and round(float(es.condition_number), 2) != 1.0),
            ("mean-best cosine over this generation's entries only", gm[1]["mean_best_cos"] == exp_cos),
            ("mean-best cosine is not the all-generations mean", gm[1]["mean_best_cos"] != all_cos),
        ]

        class S:
            pass
        st = S()
        st._state_ref = [{"evals": [], "baseline": {}, "latest_generation": None,
                          "generations": [{"generation": 1, "restart": 0, "best_gen_fitness": 0.1, "mean_fitness": 0.0},
                                          {"generation": 2, "restart": 0, "best_gen_fitness": 0.2, "mean_fitness": 0.1}]}]
        n = pc.apply_dashboard_gen_metrics(st, d)
        g = st._state_ref[0]["generations"]
        checks += [
            ("one generation filled", n == 1),
            ("gen 1 carries sigma, gen 2 unchanged", "sigma" in g[0] and "sigma" not in g[1]),
            ("existing fields kept", g[0]["best_gen_fitness"] == 0.1),
            ("latest_generation = last filled", st._state_ref[0]["latest_generation"]["generation"] == 1),
        ]
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
