"""The pre-registered decision rules: tie / better / worse / inconclusive and the 4-condition headline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttt.analysis import headline, labels_needed, verdict  # noqa: E402

CONDS = ["effb0/idrid", "effb0/messidor2", "convnext_t/idrid", "convnext_t/messidor2"]


def _v(spec):
    return pd.DataFrame([dict(Condition=c, Method=m, Verdict=v[i]) for m, v in spec.items() for i, c in enumerate(CONDS)])


def test_all_ties_means_softmax_is_sufficient():
    text, _ = headline(_v({"Temp Scaling": ["tie"] * 4, "MC-Dropout": ["tie", "inconclusive", "tie", "tie"],
                           "Deep Ensemble": ["tie", "tie", "inconclusive", "tie"]}))
    assert text.startswith("Softmax (+ temperature scaling) is sufficient")


def test_consistent_winner_is_recommended():
    text, _ = headline(_v({"Temp Scaling": ["tie"] * 4, "MC-Dropout": ["tie"] * 4,
                           "Deep Ensemble": ["better", "better", "better", "tie"]}))
    assert text == "Recommended over softmax: Deep Ensemble"


def test_a_single_loss_blocks_recommendation():
    text, _ = headline(_v({"Temp Scaling": ["tie"] * 4, "MC-Dropout": ["tie"] * 4,
                           "Deep Ensemble": ["better", "better", "better", "worse"]}))
    assert text.startswith("Mixed")


def test_verdict_categories():
    r = np.random.default_rng(0)
    assert verdict(r.normal(0.001, 0.002, 2000), "AURC")[0] == "tie"
    assert verdict(r.normal(-0.02, 0.005, 2000), "AURC")[0] == "better"        # lower AURC is better
    assert verdict(r.normal(0.03, 0.005, 2000), "AURC")[0] == "worse"
    assert verdict(r.normal(-0.005, 0.004, 2000), "AURC")[0] == "inconclusive"
    assert verdict(r.normal(0.06, 0.01, 2000), "RefSensitivity")[0] == "better"  # higher sensitivity is better


def test_labels_needed_one_step_is_a_tie():
    s = pd.DataFrame([dict(Method=m, n_local=n, P_meets_floor=p) for m, n, p in [
        ("A", 25, .9), ("A", 50, .9), ("B", 25, .5), ("B", 50, .85), ("C", 25, .1), ("C", 50, .2), ("C", 100, .3), ("C", 200, .5)]])
    need, tie = labels_needed(s)
    assert need == {"A": 25, "B": 50, "C": None}
    assert tie == {"A": "tie-best", "B": "tie-best", "C": "worse"}
