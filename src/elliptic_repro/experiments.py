"""Run every configuration x seed, then build summary tables and figures.

    python -m elliptic_repro.experiments run --seeds 5
    python -m elliptic_repro.experiments report

`run` appends to results/runs.csv after every model, so it can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected

from . import data as D
from .models import NEURAL_MODELS
from .train import fit_predict_sklearn, illicit_metrics, per_step_f1, standardize, train_neural

RESULTS = Path(__file__).resolve().parents[2] / "results"

# Weber et al. (2019), Table 1: illicit precision, recall, F1, micro-avg F1 on the test set.
PAPER = {
    ("LR", "AF"): (0.404, 0.593, 0.481, 0.931),
    ("LR", "AF+NE"): (0.537, 0.528, 0.533, 0.945),
    ("LR", "LF"): (0.348, 0.668, 0.457, 0.920),
    ("LR", "LF+NE"): (0.518, 0.571, 0.543, 0.945),
    ("RF", "AF"): (0.956, 0.670, 0.788, 0.977),
    ("RF", "AF+NE"): (0.971, 0.675, 0.796, 0.978),
    ("RF", "LF"): (0.803, 0.611, 0.694, 0.966),
    ("RF", "LF+NE"): (0.878, 0.668, 0.759, 0.973),
    ("MLP", "AF"): (0.694, 0.617, 0.653, 0.962),
    ("MLP", "AF+NE"): (0.780, 0.617, 0.689, 0.967),
    ("MLP", "LF"): (0.637, 0.662, 0.649, 0.958),
    ("MLP", "LF+NE"): (0.6819, 0.5782, 0.6258, 0.986),
    ("GCN", "AF"): (0.812, 0.512, 0.628, 0.961),
    ("SkipGCN", "AF"): (0.812, 0.623, 0.705, 0.966),
}
# The paper's Table 2 reports GCN as 0.812 / 0.623 / 0.705 (identical to Skip-GCN in Table 1).
PAPER_GCN_TABLE2_F1 = 0.705

FS4 = ("AF", "LF", "AF+NE", "LF+NE")
REPRODUCTION = (
    [("LR", fs) for fs in FS4]
    + [("RF", fs) for fs in FS4]
    + [("MLP", fs) for fs in FS4]
    + [("GCN", "AF"), ("SkipGCN", "AF")]
)
EXTENSION = [
    ("GraphSAGE", "AF"),
    ("GAT", "AF"),
    ("XGBoost", "AF"),
    ("XGBoost", "LF"),
    ("XGBoost", "AF+NE"),
    ("RF", "AGG"),
    ("MLP", "AGG"),
]
DETERMINISTIC = {"LR"}  # identical across seeds: run once
RUN_FIELDS = ["group", "model", "features", "seed", "precision", "recall", "f1", "micro_f1", "seconds"]
STEP_FIELDS = ["model", "features", "seed", "step", "f1", "n_illicit"]


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = D.load()
    train_m, test_m = ds.masks()
    y, steps = ds.y, ds.time_step
    fit_rows = steps <= D.TRAIN_LAST_STEP  # scaler statistics from training period only
    edge_index = to_undirected(torch.from_numpy(ds.edge_index), num_nodes=ds.num_nodes)
    print(f"nodes={ds.num_nodes} edges={ds.num_edges} train={train_m.sum()} test={test_m.sum()}", flush=True)

    configs = [("reproduction", *c) for c in REPRODUCTION] + [("extension", *c) for c in EXTENSION]
    if args.models:
        keep = set(args.models.split(","))
        configs = [c for c in configs if c[1] in keep]
    configs.sort(key=lambda c: c[1] != "GCN")  # GCN first: its embeddings feed the +NE variants

    runs_csv, steps_csv = out / "runs.csv", out / "per_step.csv"
    done = set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        done = set(zip(prev.model, prev.features, prev.seed))

    emb_dir = D.DEFAULT_ROOT / "cache"
    emb_dir.mkdir(parents=True, exist_ok=True)

    def gcn_embeddings(seed: int) -> np.ndarray:
        path = emb_dir / f"gcn_emb_seed{seed}_e{args.gnn_epochs}.npy"
        if not path.exists():
            Xs = standardize(ds.X, fit_rows)
            _, emb = train_neural("GCN", Xs, edge_index, y, train_m, seed=seed, epochs=args.gnn_epochs)
            np.save(path, emb)
        return np.load(path)

    for seed in range(args.seeds):
        for group, model, fs in configs:
            if (model, fs, seed) in done or (model in DETERMINISTIC and seed > 0):
                continue
            t0 = time.time()
            base = fs.replace("+NE", "")
            feats = ds.features(base)
            if fs.endswith("+NE"):
                feats = np.hstack([feats, gcn_embeddings(seed)])

            if model in NEURAL_MODELS:
                Xs = standardize(feats, fit_rows)
                graph = NEURAL_MODELS[model].graph
                epochs = args.gnn_epochs if graph else args.mlp_epochs
                pred, emb = train_neural(
                    model, Xs, edge_index if graph else None, y, train_m, seed=seed, epochs=epochs
                )
                if model == "GCN" and fs == "AF":
                    np.save(emb_dir / f"gcn_emb_seed{seed}_e{args.gnn_epochs}.npy", emb)
                pred_test = pred[test_m]
            else:
                Xm = standardize(feats, fit_rows) if model == "LR" else feats
                pred_test = fit_predict_sklearn(model, Xm[train_m], y[train_m], Xm[test_m], seed)

            y_test = y[test_m]
            m = illicit_metrics(y_test, pred_test)
            secs = round(time.time() - t0, 1)
            _append(runs_csv, RUN_FIELDS, [dict(group=group, model=model, features=fs, seed=seed, seconds=secs, **m)])
            step_f1 = per_step_f1(y_test, pred_test, steps[test_m])
            n_ill = {s: int(((steps[test_m] == s) & (y_test == 1)).sum()) for s in step_f1}
            _append(
                steps_csv,
                STEP_FIELDS,
                [dict(model=model, features=fs, seed=seed, step=s, f1=v, n_illicit=n_ill[s]) for s, v in step_f1.items()],
            )
            print(f"seed={seed} {model:9s} {fs:6s} P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} ({secs}s)", flush=True)


# ------------------------------------------------------------------ sensitivity sweep
SWEEP_MODELS = ("GCN", "SkipGCN", "MLP")
SWEEP = [  # one factor at a time, starting from the paper's configuration
    ("paper configuration", {}),
    ("directed edges", {"directed": True}),
    ("raw features (no z-scoring)", {"standardize": False}),
    ("class weighting flipped", {"flip_weight": True}),
    ("5x fewer epochs", {"epoch_scale": 0.2}),
    ("2x more epochs", {"epoch_scale": 2.0}),
    ("learning rate 1e-2", {"lr": 1e-2}),
    ("dropout 0.5", {"dropout": 0.5}),
    ("weight decay 5e-4", {"weight_decay": 5e-4}),
    ("early stopping (val = steps 30-34)", {"early_stop": True}),
]


def sweep(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = D.load()
    train_m, test_m = ds.masks()
    y, steps = ds.y, ds.time_step
    fit_rows = steps <= D.TRAIN_LAST_STEP
    und = to_undirected(torch.from_numpy(ds.edge_index), num_nodes=ds.num_nodes)
    directed = torch.from_numpy(ds.edge_index)
    feats = ds.features("AF")
    rows = []
    for name, f in SWEEP:
        for model in SWEEP_MODELS:
            graph = NEURAL_MODELS[model].graph
            if f.get("directed") and not graph:
                continue
            X = standardize(feats, fit_rows) if f.get("standardize", True) else feats.astype(np.float32)
            base_epochs = args.gnn_epochs if graph else args.mlp_epochs
            tm, vm = train_m, None
            if f.get("early_stop"):
                tm = train_m & (steps <= 29)
                vm = train_m & (steps >= 30)
            for seed in range(args.seeds):
                t0 = time.time()
                pred, _ = train_neural(
                    model, X, (directed if f.get("directed") else und) if graph else None, y, tm, seed=seed,
                    epochs=max(1, int(base_epochs * f.get("epoch_scale", 1.0))), lr=f.get("lr", 1e-3),
                    weighted=(not graph) if f.get("flip_weight") else None, dropout=f.get("dropout", 0.0),
                    weight_decay=f.get("weight_decay", 0.0), val_mask=vm)
                m = illicit_metrics(y[test_m], pred[test_m])
                rows.append({"factor": name, "model": model, "seed": seed, **m, "seconds": round(time.time() - t0, 1)})
                print(f"{name:38s} {model:8s} seed={seed} F1={m['f1']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sweep.csv", index=False)
    g = df.groupby(["factor", "model"], sort=False).f1.agg(["mean", "std"]).reset_index()
    base = g[g.factor == "paper configuration"].set_index("model")["mean"]
    tbl = [[r.factor, r.model, f"{r.mean:.3f} ± {r.std:.3f}", f"{r.mean - base[r.model]:+.3f}",
            f"{PAPER[(r.model, 'AF')][2]:.3f}"] for r in g.itertuples()]
    md = ["## Sensitivity of the neural baselines (AF features, illicit F1, mean ± std over "
          f"{args.seeds} seeds)", _md_table(["Change from paper setup", "Model", "F1", "Δ vs paper setup",
                                             "Paper F1"], tbl)]
    (out / "sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


# ------------------------------------------------------------------ report
def _fmt(mean: float, std: float, n: int) -> str:
    return f"{mean:.3f}" if n <= 1 or np.isnan(std) else f"{mean:.3f} ± {std:.3f}"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["group", "model", "features"], sort=False)
    s = g[["precision", "recall", "f1", "micro_f1"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_seeds"] = g.size()
    s = s.reset_index()
    s["paper_f1"] = [PAPER.get((m, f), (np.nan,) * 4)[2] for m, f in zip(s.model, s.features)]
    s["delta_f1"] = s.f1_mean - s.paper_f1
    return s


def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    runs = pd.read_csv(out / "runs.csv")
    s = summarize(runs)
    s.to_csv(out / "summary.csv", index=False)

    rep = s[s.group == "reproduction"]
    rep_rows = []
    for r in rep.itertuples():
        paper = PAPER[(r.model, r.features)]
        rep_rows.append([
            r.model, r.features,
            _fmt(r.precision_mean, r.precision_std, r.n_seeds),
            _fmt(r.recall_mean, r.recall_std, r.n_seeds),
            _fmt(r.f1_mean, r.f1_std, r.n_seeds),
            f"{paper[2]:.3f}", f"{r.delta_f1:+.3f}", str(r.n_seeds),
        ])
    ext_rows = [
        [r.model, r.features, _fmt(r.precision_mean, r.precision_std, r.n_seeds),
         _fmt(r.recall_mean, r.recall_std, r.n_seeds), _fmt(r.f1_mean, r.f1_std, r.n_seeds), str(r.n_seeds)]
        for r in s[s.group == "extension"].itertuples()
    ]
    md = [
        "## Reproduction vs. paper (illicit class, test steps 35-49)",
        _md_table(["Model", "Features", "Precision", "Recall", "F1", "Paper F1", "Δ F1", "Seeds"], rep_rows),
        "",
        f"Paper Table 2 lists GCN illicit F1 as {PAPER_GCN_TABLE2_F1:.3f} (Table 1: 0.628).",
        "",
        "## Extensions and ablations",
        _md_table(["Model", "Features", "Precision", "Recall", "F1", "Seeds"], ext_rows),
    ]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    _plot_per_step(out)


def _plot_per_step(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = pd.read_csv(out / "per_step.csv")
    show = [("RF", "AF"), ("XGBoost", "AF"), ("GCN", "AF"), ("SkipGCN", "AF"),
            ("GraphSAGE", "AF"), ("GAT", "AF"), ("LR", "AF")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    counts = steps.drop_duplicates("step").set_index("step").n_illicit.sort_index()
    ax2 = ax.twinx()
    ax2.bar(counts.index, counts.values, color="#d9d9d9", width=0.7, zorder=0)
    ax2.set_ylabel("illicit transactions in step")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for model, fs in show:
        sub = steps[(steps.model == model) & (steps.features == fs)]
        if sub.empty:
            continue
        curve = sub.groupby("step").f1.mean()
        ax.plot(curve.index, curve.values, marker="o", ms=3, lw=1.5, label=f"{model} ({fs})")
    ax.axvline(D.SHUTDOWN_STEP, color="k", ls="--", lw=1)
    ax.text(D.SHUTDOWN_STEP + 0.2, 0.95, "dark-market\nshutdown", fontsize=8, va="top")
    ax.set_xlabel("time step (test period)")
    ax.set_ylabel("illicit F1 (mean over seeds)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    ax.set_title("Illicit-class F1 per test time step")
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "illicit_f1_per_step.png", dpi=150)
    print(f"wrote {out / 'figures' / 'illicit_f1_per_step.png'}")


def main() -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(prog="elliptic-repro")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--gnn-epochs", type=int, default=1000)  # paper
    r.add_argument("--mlp-epochs", type=int, default=200)  # paper
    r.add_argument("--models", default="", help="comma list, e.g. RF,GCN")
    r.add_argument("--out", default=str(RESULTS))
    rp = sub.add_parser("report")
    rp.add_argument("--out", default=str(RESULTS))
    sw = sub.add_parser("sweep")
    sw.add_argument("--seeds", type=int, default=3)
    sw.add_argument("--gnn-epochs", type=int, default=1000)
    sw.add_argument("--mlp-epochs", type=int, default=200)
    sw.add_argument("--out", default=str(RESULTS))
    args = p.parse_args()
    {"run": run, "report": report, "sweep": sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
