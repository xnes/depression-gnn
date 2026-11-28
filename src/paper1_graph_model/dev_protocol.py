"""Comparison under the development-set protocol of prior work (separate analysis, not protocol v2.1).

Reproduces the selection scheme of the public InductGCN code of Burdisso et al.
(github.com/idiap/Node_weighted_GCN_for_depression_detection): train on the DAIC-WOZ train partition,
evaluate on the development partition after every epoch, keep the epoch with the best macro F1, tune
hyperparameters with Optuna on that same development score, and report the best development score.
Predictions use argmax (probability >= 0.5); there is no calibrated threshold.

Selection and reporting happen on the same 33 participants, so the reported scores are optimistic by
construction. This analysis exists only to place our models on the scale prior work reports and to check
the InductGCN reimplementation. It never touches the DAIC-WOZ test partition or E-DAIC, and it does not
change the frozen configuration (results/paper1/FROZEN.md).

The training loop is the one of `experiment.train_member` (same loss, optimizer, schedule and clipping),
with a development evaluation after each epoch. `train_member` itself is left unchanged.

`prior_work=True` (InductGCN only) instead follows the settings of the prior-work code (main.py,
read 2026-11-28): learning rate in [1e-7, 1e-3] and 50 to 10,000 full-batch epochs, both log-scale;
balanced class weights, plain cross-entropy, AdamW without an explicit weight decay (library default
0.01), no scheduler and no gradient clipping; TF-IDF with English stop words and the library tokenizer,
no frequency filtering, ANOVA top 250 words, PMI window 3, hidden size 64, dropout 0.5.
Remaining known differences: our transcripts have tags and synchronization markers removed, and the
graph normalization is ours.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score, roc_auc_score

from src.paper1_graph_model.corpus import Cohort
from src.paper1_graph_model.experiment import (ARCHITECTURES, FeatureScaler, LabelSmoothingCE, ModelSpec,
                                               _tensors, class_weights, fit_builder, new_graph, set_seed,
                                               suggest)
from src.paper1_graph_model.graph import WordGraphBuilder

ARGMAX_THRESHOLD = 0.5

# m = 1 gives sklearn's balanced class weights; 0.01 is the AdamW default the prior-work code relies on.
PRIOR_WORK_HP = {"hidden_dim": 64, "dropout": 0.5, "vocab_size": 250, "window_size": 3,
                 "weight_decay": 0.01, "m": 1.0}


class PriorWorkWordGraphBuilder(WordGraphBuilder):
    """Word graph with the vectorizer settings of the prior-work code (no frequency filtering)."""

    def fit(self, texts: list[str], labels: np.ndarray) -> "PriorWorkWordGraphBuilder":
        tmp = TfidfVectorizer(stop_words="english")
        x = tmp.fit_transform(texts)
        k = min(self.vocab_size, x.shape[1])
        keep = SelectKBest(f_classif, k=k).fit(x, labels).get_support(indices=True)
        self.vocab = tmp.get_feature_names_out()[keep]
        self.vectorizer = TfidfVectorizer(vocabulary=self.vocab).fit(texts)
        self.vocab_adj = self._vocab_adjacency(texts)
        self.docs_train = self.doc_features(texts)
        return self


_PRIOR_CACHE: dict = {}


def _prior_builder(hp: dict, train: Cohort) -> PriorWorkWordGraphBuilder:
    key = (tuple(train.ids), hp["vocab_size"], hp["window_size"])
    if key not in _PRIOR_CACHE:
        _PRIOR_CACHE[key] = PriorWorkWordGraphBuilder(hp["vocab_size"], hp["window_size"]).fit(train.texts,
                                                                                               train.y)
    return _PRIOR_CACHE[key]


def suggest_prior_work(trial) -> dict:
    """Search space of the prior-work code: learning rate and number of epochs only."""
    return {**PRIOR_WORK_HP,
            "lr": trial.suggest_float("lr", 1e-7, 1e-3, log=True),
            "epochs": trial.suggest_int("epochs", 50, 10000, log=True)}


def dev_curve(spec: ModelSpec, hp: dict, train: Cohort, dev: Cohort, seed: int, device,
              prior_work: bool = False) -> np.ndarray:
    """Train on `train` for hp["epochs"] epochs; return dev probabilities after each epoch, (epochs, n_dev)."""
    if prior_work and spec.arch != "inductgcn":
        raise ValueError("prior_work settings are defined for InductGCN only")
    builder = _prior_builder(hp, train) if prior_work else fit_builder(spec, hp, train)
    scaler = FeatureScaler(spec, train)
    g_train, g_dev = new_graph(spec, builder, None), new_graph(spec, builder, dev)
    x, ei, ew = _tensors(g_train, device)
    xd, eid, ewd = _tensors(g_dev, device)
    prof, prof_dev = scaler(train), scaler(dev)
    p = torch.tensor(prof, device=device) if prof.shape[1] else None
    pd_ = torch.tensor(prof_dev, device=device) if prof_dev.shape[1] else None

    set_seed(seed)
    target = torch.tensor(train.y, dtype=torch.long, device=device)
    model = ARCHITECTURES[spec.arch](g_train.n_vocab, prof.shape[1], hidden_dim=hp["hidden_dim"],
                                     heads=hp.get("heads", 2), dropout=hp["dropout"]).to(device)
    weight = torch.tensor(class_weights(train.y, hp["m"]), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight) if prior_work else LabelSmoothingCE(weight)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = None if prior_work else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    curve = np.zeros((hp["epochs"], len(dev.y)), dtype=np.float32)
    for epoch in range(hp["epochs"]):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x, ei, ew, p, g_train.train_slice), target)
        loss.backward()
        if not prior_work:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        if sched is not None:
            sched.step()
        model.eval()
        with torch.no_grad():
            curve[epoch] = F.softmax(model(xd, eid, ewd, pd_, g_dev.new_slice), dim=1)[:, 1].cpu().numpy()
    return curve


def curve_scores(y: np.ndarray, curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Macro F1 at argmax and ROC-AUC on the development set, per epoch."""
    f1 = np.array([f1_score(y, (pr >= ARGMAX_THRESHOLD).astype(int), average="macro") for pr in curve])
    auc = np.array([roc_auc_score(y, pr) for pr in curve])
    return f1, auc


def best_epoch(y: np.ndarray, curve: np.ndarray) -> dict:
    """Epoch with the highest dev macro F1 (first one on ties), as in the prior-work code."""
    f1, auc = curve_scores(y, curve)
    e = int(np.argmax(f1))
    return {"epoch": e + 1, "f1_macro": float(f1[e]), "roc_auc": float(auc[e]),
            "f1_last": float(f1[-1]), "roc_auc_last": float(auc[-1])}


def tune_dev(spec: ModelSpec, train: Cohort, dev: Cohort, n_trials: int, seed: int, device,
             storage: str | None = None, study_name: str | None = None, prior_work: bool = False):
    """Optuna on the best-epoch dev macro F1: restricted space of v2.1, or the prior-work settings."""
    import optuna
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                storage=storage, study_name=study_name or f"{spec.name} [dev-protocol]",
                                load_if_exists=storage is not None)

    def objective(trial):
        hp = suggest_prior_work(trial) if prior_work else suggest(trial, spec, "restricted")
        best = best_epoch(dev.y, dev_curve(spec, hp, train, dev, seed, device, prior_work))
        for k, v in best.items():
            trial.set_user_attr(k, v)
        return best["f1_macro"]

    remaining = n_trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    return study


def seed_spread(spec: ModelSpec, hp: dict, epoch: int, train: Cohort, dev: Cohort, seeds: list[int],
                device, prior_work: bool = False) -> dict:
    """Re-train the selected configuration with other seeds.

    Reports the dev scores at the selected epoch (fixed, as a deployed model would use it) and the
    best-epoch dev F1 of each seed, to show how much of the selected score is seed luck.
    """
    at_epoch, best_f1 = [], []
    for s in seeds:
        curve = dev_curve(spec, hp, train, dev, s, device, prior_work)
        f1, auc = curve_scores(dev.y, curve)
        at_epoch.append((f1[epoch - 1], auc[epoch - 1]))
        best_f1.append(f1.max())
    at_epoch = np.array(at_epoch)
    return {"n_seeds": len(seeds),
            "f1_at_epoch_mean": float(at_epoch[:, 0].mean()), "f1_at_epoch_sd": float(at_epoch[:, 0].std(ddof=1)),
            "auc_at_epoch_mean": float(at_epoch[:, 1].mean()), "auc_at_epoch_sd": float(at_epoch[:, 1].std(ddof=1)),
            "f1_best_epoch_mean": float(np.mean(best_f1)), "f1_best_epoch_sd": float(np.std(best_f1, ddof=1))}
