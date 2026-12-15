"""New DL candidates of config/dl_plan.yaml, on top of 경호's heat_dl (Windows inputs, 1:1 base + residual, early
stopping on the two 13-week blocks before the origin, seeds 42-44). Registered in heat_ml.common.candidates.

dl_xrank   all units of one origin in one batch; MLP token per unit -> 1 Transformer encoder layer across units
           (no positions) -> 13 log residuals on the heat_dl base. Loss WAPE + lambda x ListNet over units.
           lambda in {0, 0.3, 1}, chosen at each origin by the mean rank correlation of g on the two inner blocks.
dl_graph   heat_dl GRU (c) encoder -> 2 mean-aggregation GraphSAGE layers over adjacent units (self included,
           residual) -> heat_dl GRU decoder. Loss WAPE, as heat_dl. Graph: heat_ml/common/graph (dong_graph.py).
Controls   dl_xrank_l0 (lambda fixed 0), dl_graph_placebo (degree-preserving random graph), dl_gru_c (heat_dl GRU (c)
           through this runner, to check that it reproduces 경호's forecasts).

g (ListNet target) = log(sum of the 13 target weeks) - log(reference): reference = the same 13 weeks a year earlier,
or the 13 weeks ending at the origin when a year-earlier week is before the data, missing or in an anomaly window.
ListNet = KL(softmax(g / tau) || softmax(g_hat / tau)), tau = sd of g over units at that origin.
Training labels are the corrected input series as of the origin (heat_dl); validation drops anomaly target weeks
(heat_dl mask_valid), training does not (heat_dl default).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from heat_dl.models import GRU, base_of
from heat_dl.run import CONFIGS
from heat_dl.train import forecast as heat_dl_forecast
from heat_dl.windows import Windows
from heat_ml.data import HORIZON, WEEK

torch.set_num_threads(1)

SEEDS = (42, 43, 44)
MAX_EPOCHS = 150
PATIENCE = 15
HISTORY = 26
VARIANT_C = dict(base_step=True, log_scale=False)
LAMBDAS = (0.0, 0.3, 1.0)
GRAPH = Path(__file__).resolve().parent / "graph"
LY = 52


# ---------------------------------------------------------------- data
_windows = {}


def windows_for(panel):
    key = id(panel)
    if key not in _windows:
        _windows[key] = Windows(panel, history=HISTORY, **VARIANT_C)
    return _windows[key]


def references(win, Y, i):
    """Reference sum per unit for origin index i, and whether it is the year-earlier window."""
    U = Y.shape[1]
    t = np.arange(i + 1, i + 1 + HORIZON) - LY
    ref = np.full(U, np.nan)
    ly = np.zeros(U, bool)
    if t[0] >= 0 and not win.cal[t, 4].any():
        block = Y[t]
        ok = np.isfinite(block).all(0) & (np.nansum(block, 0) > 0)
        ref[ok], ly[ok] = block[:, ok].sum(0), True
    recent = Y[i - HORIZON + 1:i + 1]
    ok_r = ~ly & np.isfinite(recent).all(0) & (np.nansum(recent, 0) > 0)
    ref[ok_r] = recent[:, ok_r].sum(0)
    return ref, ly


def groups(win, values, origins, labels, adjacency=None, valid=False):
    """One dict of tensors per origin (all its units), heat_dl Windows inputs plus ListNet reference and graph."""
    data = win.build(values, origins, labels)
    Y = values.reindex(win.weeks).to_numpy(dtype="float64")
    out, ly_share = [], []
    for s in np.unique(data["origin"]):
        rows = np.flatnonzero(data["origin"] == s)
        unit = data["unit"][rows]
        ref, ly = references(win, Y, win.index(pd.Timestamp(s)))
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
        g = {"hist": f(data["hist"][rows]), "fut": f(data["fut"][rows]), "static": f(data["static"][rows]),
             "unit": torch.as_tensor(unit, dtype=torch.long), "target": f(np.nan_to_num(data["target"][rows])),
             "scale": f(data["scale"][rows]), "weight": f(data["clean"][rows] if valid else np.ones_like(data["clean"][rows])),
             "ref": f(ref[unit]), "units": unit, "origin": pd.Timestamp(s)}
        if adjacency is not None:
            a = adjacency[np.ix_(unit, unit)]
            g["A"] = f(a / a.sum(1, keepdims=True))
        ly_share.append(float(ly[unit].mean()))
        out.append(g)
    return out, ly_share


@lru_cache(maxsize=2)
def adjacency(kind, units):
    edges = pd.read_csv(GRAPH / ("edges.csv" if kind == "real" else "edges_placebo.csv"), dtype=str)
    pos = {u: k for k, u in enumerate(units)}
    a = np.eye(len(units))
    for x, y in zip(edges.unit_a, edges.unit_b):
        a[pos[x], pos[y]] = a[pos[y], pos[x]] = 1
    return a


# ---------------------------------------------------------------- models
class XRank(nn.Module):
    def __init__(self, L, c_h, c_f, n_units, c_s, emb=4, hidden=64, d=32, heads=4, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_units, emb)
        self.enc = nn.Sequential(nn.Linear(L * c_h + 13 * c_f + c_s + emb, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, d))
        self.att = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.head = nn.Linear(d, 13)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, g):
        x = torch.cat([g["hist"].flatten(1), g["fut"].flatten(1), g["static"], self.emb(g["unit"])], 1)
        tok = self.att(self.enc(x)[None])[0]
        return base_of(g["fut"]) + self.head(tok)


class GraphGRU(GRU):
    def __init__(self, L, c_h, c_f, n_units, c_s, emb=8, hidden=64, dropout=0.2, layers=2):
        super().__init__(L, c_h, c_f, n_units, emb=emb, hidden=hidden, dropout=dropout, c_s=c_s)
        self.sage = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, g):
        _, h = self.rnn(g["hist"])
        z = h[-1]
        for lin in self.sage:
            z = z + self.drop(torch.relu(lin(torch.cat([z, g["A"] @ z], 1))))
        parts = [z, g["fut"].flatten(1), g["static"], self.emb(g["unit"])]
        return base_of(g["fut"]) + self.dec(torch.cat(parts, 1))


# ---------------------------------------------------------------- loss and training
def wape(out, g, weight):
    w = g["scale"][:, None] * weight
    return (w * (torch.exp(out) - g["target"]).abs()).sum() / (w * g["target"]).sum().clamp_min(1e-6)


def g_values(out, g):
    level = torch.log((torch.exp(out) * g["scale"][:, None]).sum(1))
    truth = torch.log((g["target"] * g["scale"][:, None]).sum(1).clamp_min(1e-9))
    ok = torch.isfinite(g["ref"]) & (g["ref"] > 0) & (g["target"] > 0).all(1)
    ref = torch.log(g["ref"].clamp_min(1e-9))
    return level - ref, truth - ref, ok


def listnet(out, g):
    pred, truth, ok = g_values(out, g)
    if ok.sum() < 10:
        return out.sum() * 0
    tau = truth[ok].std().clamp_min(1e-6).detach()
    p = torch.softmax(truth[ok] / tau, 0)
    return (p * (torch.log(p.clamp_min(1e-12)) - torch.log_softmax(pred[ok] / tau, 0))).sum()


def loss_of(model, g, lam, weight):
    out = model(g)
    loss = wape(out, g, weight)
    if lam > 0:
        loss = loss + lam * listnet(out, g)
    return loss


def make_model(kind, sample, n_units):
    L, c_h = sample["hist"].shape[1:]
    c_f, c_s = sample["fut"].shape[2], sample["static"].shape[1]
    return (XRank if kind == "xrank" else GraphGRU)(L, c_h, c_f, n_units, c_s)


def fit(kind, train, n_units, epochs, seed, lam, valid=None):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(kind, train[0], n_units)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_epoch, bad, state = np.inf, 0, 0, None
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for k in rng.permutation(len(train)):
            opt.zero_grad()
            loss_of(model, train[k], lam, train[k]["weight"]).backward()
            opt.step()
        if valid is not None:
            model.eval()
            with torch.no_grad():
                score = float(np.mean([float(loss_of(model, v, lam, v["weight"])) for v in valid]))
            if score < best - 1e-6:
                best, best_epoch, bad = score, epoch, 0
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if state is not None:
        model.load_state_dict(state)
    return model, best_epoch, best


def predict(model, g):
    model.eval()
    with torch.no_grad():
        return np.exp(model(g).numpy()) * g["scale"].numpy()[:, None]


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def valid_rank(preds_by_group, valid):
    out = []
    for p, v in zip(preds_by_group, valid):
        pred, truth, ok = g_values(torch.log(torch.as_tensor(p / v["scale"].numpy()[:, None], dtype=torch.float32)), v)
        ok = ok.numpy()
        out.append(spearman(pred.numpy()[ok], truth.numpy()[ok]))
    return float(np.mean(out))


def run(kind, panel, origin, future, lambdas=(0.0,), graph=None):
    win = windows_for(panel)
    values = panel.corrected(origin)
    units = tuple(win.units)
    A = None if graph is None else adjacency(graph, units)
    all_origins = win.training_origins(origin)
    inner = origin - 2 * HORIZON * WEEK
    valid, _ = groups(win, values, [inner, origin - HORIZON * WEEK], values, A, valid=True)
    train_es, _ = groups(win, values, all_origins[all_origins <= inner - HORIZON * WEEK], values, A)
    full, ly_share = groups(win, values, all_origins, values, A)
    test, _ = groups(win, values, [origin], None, A)
    for name, part in (("valid", valid), ("train_es", train_es), ("full", full)):
        last = max(x["origin"] for x in part) + HORIZON * WEEK
        assert last <= origin, f"{name} labels reach {last.date()} after origin {origin.date()}"
    n = len(units)
    # early stopping (and lambda choice) on the inner blocks
    trials = {}
    for lam in lambdas:
        fits = [fit(kind, train_es, n, MAX_EPOCHS, seed, lam, valid) for seed in SEEDS]
        vp = [np.mean([predict(m, v) for m, _, _ in fits], axis=0) for v in valid]
        trials[lam] = {"epochs": [max(e, 1) for _, e, _ in fits], "valid_loss": [round(b, 5) for _, _, b in fits],
                       "valid_rank": round(valid_rank(vp, valid), 4)}
    lam = lambdas[0]
    for cand in lambdas[1:]:
        if trials[cand]["valid_rank"] > trials[lam]["valid_rank"]:
            lam = cand
    preds = []
    for seed, epochs in zip(SEEDS, trials[lam]["epochs"]):
        model, _, _ = fit(kind, full, n, epochs, seed, lam)
        preds.append(predict(model, test[0]))
    pred = np.mean(preds, axis=0)                                   # present units x 13
    audit = {"lambda": lam, "trials": {str(k): v for k, v in trials.items()}, "train_es_origins": len(train_es),
             "full_origins": len(full), "first_train_origin": str(all_origins[0].date()),
             "reference_last_year_share": round(float(np.mean(ly_share)), 3)}
    return to_future(future, [units[u] for u in test[0]["units"]], pred, audit)


def to_future(future, units, pred, audit):
    """Rows of `future` (h, unit); units missing from the DL test set fall back to seasonal_aligned_level."""
    table = pd.DataFrame(pred, index=pd.Index(units, name="unit"), columns=range(1, HORIZON + 1))
    long = table.stack().rename("p")
    key = pd.MultiIndex.from_arrays([future.unit.astype(str).to_numpy(), future.h.to_numpy()])
    p = np.array(long.reindex(key).to_numpy(), dtype="float64")
    miss = ~np.isfinite(p)
    p[miss] = future.seasonal_aligned_level.to_numpy()[miss]
    still = ~np.isfinite(p)
    p[still] = 0.0
    audit.update(fallback_rows=int(miss.sum()), zero_rows=int(still.sum()))
    return np.clip(p, 0, None), audit


# ---------------------------------------------------------------- registered entry points
def dl_xrank(panel, origin, future):
    return run("xrank", panel, origin, future, LAMBDAS)


def dl_xrank_l0(panel, origin, future):
    return run("xrank", panel, origin, future, (0.0,))


def dl_graph(panel, origin, future):
    return run("graph", panel, origin, future, (0.0,), graph="real")


def dl_graph_placebo(panel, origin, future):
    return run("graph", panel, origin, future, (0.0,), graph="placebo")


def dl_gru_c(panel, origin, future):
    win = windows_for(panel)
    test, pred, meta = heat_dl_forecast({**CONFIGS["gru"]}, win, origin, seeds=SEEDS, max_epochs=MAX_EPOCHS)
    audit = {"epochs": [s["epochs"] for s in meta["seeds"]], "full_rows": meta["full_rows"]}
    return to_future(future, [win.units[u] for u in test["unit"]], pred, audit)
