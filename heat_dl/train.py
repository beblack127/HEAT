"""Train one model at one cutoff: early stopping on the two 13-week blocks before the cutoff,
then refit on every labelled origin for the chosen number of epochs. Seeds are averaged."""

import numpy as np
import torch

torch.set_num_threads(1)

from heat_ml.data import HORIZON, WEEK

from .models import MODELS


def tensors(data, stats, mask=False):
    static = data["static"].copy()
    static[:, 0] = (static[:, 0] - stats[0]) / stats[1]
    f = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)  # noqa: E731
    return (f(data["hist"]), f(data["fut"]), f(static), f(data["unit"], torch.long),
            f(np.nan_to_num(data["target"])), f(data["scale"]),
            f(data["clean"] if mask else np.ones_like(data["clean"])))


def wape_loss(out, target, scale, weight):
    """Absolute error in original units / total actual: the batch WAPE (weight 0 drops a week)."""
    w = scale[:, None] * weight
    return (w * (torch.exp(out) - target).abs()).sum() / (w * target).sum().clamp_min(1e-6)


def make(cfg, data, n_units):
    L, c_h = data["hist"].shape[1:]
    c_f = data["fut"].shape[2]
    return MODELS[cfg["model"]](L, c_h, c_f, n_units, **cfg.get("params", {}))


def fit(cfg, train, n_units, epochs, seed, valid=None, patience=15):
    torch.manual_seed(seed); np.random.seed(seed)
    stats = (train["static"][:, 0].mean(), train["static"][:, 0].std() + 1e-6)
    tr = tensors(train, stats, cfg.get("mask_train", False))
    va = None if valid is None else tensors(valid, stats, cfg.get("mask_valid", True))
    model = make(cfg, train, n_units)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
    n, bs = len(tr[0]), cfg.get("batch", 256)
    best, best_epoch, history, bad = np.inf, 0, [], 0
    state = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n)
        for k in range(0, n, bs):
            b = order[k:k + bs]
            opt.zero_grad()
            loss = wape_loss(model(*(t[b] for t in tr[:4])), tr[4][b], tr[5][b], tr[6][b])
            loss.backward()
            opt.step()
        if va is not None:
            model.eval()
            with torch.no_grad():
                score = float(wape_loss(model(*va[:4]), va[4], va[5], va[6])) * 100
            history.append(score)
            if score < best - 1e-4:
                best, best_epoch, bad = score, epoch, 0
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if va is not None and state is not None:
        model.load_state_dict(state)
    return model, stats, {"best_valid_wape": best, "best_epoch": best_epoch, "curve": history}


def predict(model, stats, data):
    model.eval()
    with torch.no_grad():
        out = model(*tensors(data, stats)[:4]).numpy()
    return np.exp(out) * data["scale"][:, None]                 # rows × 13 in original units


def forecast(cfg, windows, origin, seeds=(0, 1, 2, 3, 4), max_epochs=150):
    panel = windows.panel
    values = panel.corrected(origin)
    n_units = len(windows.units)
    all_origins = windows.training_origins(origin)
    # Two non-overlapping 13-week validation blocks ending at the cutoff (origins c-26w and c-13w);
    # the early-stopping fit only sees labels that end before the first block starts.
    inner = origin - 2 * HORIZON * WEEK
    valid = windows.build(values, [inner, origin - HORIZON * WEEK], values)
    train_es = windows.build(values, all_origins[all_origins <= inner - HORIZON * WEEK], values)
    full = windows.build(values, all_origins, values)
    test = windows.build(values, [origin])
    preds, audits = [], []
    for seed in seeds:
        _, _, audit = fit(cfg, train_es, n_units, max_epochs, seed, valid)
        epochs = max(audit["best_epoch"], 1)
        model, stats, _ = fit(cfg, full, n_units, epochs, seed)
        preds.append(predict(model, stats, test))
        audits.append({"seed": seed, "epochs": epochs, "valid_wape": audit["best_valid_wape"]})
    meta = {"train_es_rows": len(train_es["unit"]), "valid_rows": len(valid["unit"]),
            "valid_origins": sorted({str(o)[:10] for o in valid["origin"]}),
            "full_rows": len(full["unit"]), "first_train_origin": str(all_origins[0].date()),
            "seeds": audits}
    return test, np.mean(preds, axis=0), meta
