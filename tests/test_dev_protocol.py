"""Smoke test of the development-set comparison protocol on a tiny synthetic corpus (run in Colab)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch_geometric")
import torch  # noqa: E402

from src.paper1_graph_model import dev_protocol as dp  # noqa: E402
from src.paper1_graph_model import experiment as ex  # noqa: E402
from test_experiment import CATS, HP, _cohort  # noqa: E402  (pytest puts tests/ on sys.path)

CPU = torch.device("cpu")


@pytest.mark.parametrize("arch,graph,views", [
    ("inductgcn", "words", ()),
    ("gat", "empath", ("temporal", "paralinguistic", "psycholinguistic")),
])
def test_dev_curve_and_best_epoch(arch: str, graph: str, views: tuple) -> None:
    spec = ex.ModelSpec(f"dev-{arch}-{graph}", arch, graph, views, empath_categories=CATS)
    train, dev = _cohort("train", 20, 4), _cohort("dev", 8, 5)
    curve = dp.dev_curve(spec, HP, train, dev, seed=0, device=CPU)
    assert curve.shape == (HP["epochs"], 8) and np.all((curve >= 0) & (curve <= 1))
    best = dp.best_epoch(dev.y, curve)
    assert 1 <= best["epoch"] <= HP["epochs"] and 0 <= best["f1_macro"] <= 1
    f1, _ = dp.curve_scores(dev.y, curve)
    assert best["f1_macro"] == pytest.approx(f1.max())


def test_prior_work_settings() -> None:
    spec = ex.ModelSpec("dev-prior", "inductgcn", "words", ())
    train, dev = _cohort("train", 20, 8), _cohort("dev", 8, 9)
    hp = {**dp.PRIOR_WORK_HP, "lr": 1e-3, "epochs": 5}
    curve = dp.dev_curve(spec, hp, train, dev, seed=0, device=CPU, prior_work=True)
    assert curve.shape == (5, 8) and np.all((curve >= 0) & (curve <= 1))
    with pytest.raises(ValueError):
        dp.dev_curve(ex.ModelSpec("x", "gcn", "empath", (), CATS), hp, train, dev, 0, CPU, prior_work=True)


def test_tune_dev_and_seed_spread() -> None:
    spec = ex.ModelSpec("dev-tune", "inductgcn", "words", ())
    train, dev = _cohort("train", 20, 6), _cohort("dev", 8, 7)
    study = dp.tune_dev(spec, train, dev, n_trials=2, seed=0, device=CPU)
    assert len(study.trials) == 2 and {"epoch", "roc_auc"} <= set(study.best_trial.user_attrs)
    hp = ex.hp_from_params(spec, study.best_params)
    spread = dp.seed_spread(spec, hp, study.best_trial.user_attrs["epoch"], train, dev, [1, 2], CPU)
    assert spread["n_seeds"] == 2 and 0 <= spread["f1_at_epoch_mean"] <= 1
