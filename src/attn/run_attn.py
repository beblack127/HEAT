"""Walk-forward TFT / TimeXer forecasts (config/jaemin_plan.yaml), CPU or one GPU (--device gpu, e.g. Kaggle T4).

Origins: every Monday 2024-03-25 .. 2025-05-26 (covers the 34 masked emerging origins and the 40 level origins).
Refit at every --refit-every-th origin on rows with ds <= that origin (validation = its last 26 weeks, anomaly weeks
carry no loss via available_mask); later origins up to the next refit reuse that model with inputs up to their own
origin. Target y = log1p(weekly daily mean, chosen correction); output = expm1 of the 0.1 / 0.5 / 0.9 quantiles.
TFT gets the calendar and last year's same week as future inputs; TimeXer takes no future inputs in neuralforecast,
so it gets the same values 13 weeks ahead as history inputs (lead13_*).
Usage: python run_attn.py --model tft|timexer --panel panel_s4.csv.gz --static static.csv --seeds 0,1,2
       --out out_dir [--threads 16] [--refit-every 4] [--origins 2024-03-25,2025-05-26] [--max-steps 300] [--device cpu|gpu]
"""
import argparse, os, time
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--static", required=True)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--refit-every", type=int, default=4); ap.add_argument("--origins", default="2024-03-25,2025-05-26")
ap.add_argument("--max-steps", type=int, default=300); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--light", action="store_true", help="TimeXer light (CPU): only the two lead13 inputs, no static inputs")
ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
ap.add_argument("--target", default="level", choices=["level", "yoy"], help="yoy: learn log1p(y) - ly_log, add ly_log back (post-hoc A)")
ap.add_argument("--loss", default="mq", choices=["mq", "agg"], help="agg: plus the loss on 1/4/13-week means (post-hoc B)")
a = ap.parse_args()
if a.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.set_num_threads(a.threads)
import logging
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR); logging.getLogger("lightning").setLevel(logging.ERROR)
from neuralforecast import NeuralForecast
from neuralforecast.models import TFT, TimeXer
from neuralforecast.losses.pytorch import MQLoss


class AggMQLoss(MQLoss):
    """Weekly multi-quantile loss + the mean of the same loss on the masked means over the first 1, 4, 13 weeks."""
    def __call__(self, y, y_hat, y_insample=None, mask=None):
        base = super().__call__(y, y_hat, y_insample=y_insample, mask=mask)
        yh = y_hat if y_hat.ndim == 4 else y_hat.unsqueeze(-1)            # [B, h, N, Q]
        m = torch.ones_like(y) if mask is None else mask                  # [B, h, N]
        q = self.quantiles.to(y.device)[None, None, :]
        aux = []
        for k in (1, 4, 13):
            mk = m[:, :k]; w = mk.sum(1)                                   # [B, N]
            ok = w > 0
            if not ok.any():
                continue
            ym = (y[:, :k] * mk).sum(1) / w.clamp(min=1)                  # [B, N]
            yhm = (yh[:, :k] * mk.unsqueeze(-1)).sum(1) / w.clamp(min=1).unsqueeze(-1)   # [B, N, Q]
            e = yhm - ym.unsqueeze(-1)
            l = (q * torch.clamp(-e, min=0) + (1 - q) * torch.clamp(e, min=0)).mean(-1)
            aux.append(l[ok].mean())
        return base + (sum(aux) / len(aux) if aux else 0.0)

H, INPUT = 13, 26
FUTR = ["ly_log", "ly_missing", "hol_pre", "hol_week", "hol_post", "fixed_hol", "in_term", "term_start", "woy_sin", "woy_cos"]
HIST = ["chg4", "chg13", "chg26_39"]
LEAD = ["lead13_ly_log", "lead13_hol_week"]
STAT = ["size_log", "type_0", "type_1", "type_2", "type_3"]
df = pd.read_csv(a.panel, parse_dates=["ds"], dtype={"unique_id": str})
if a.target == "yoy":
    df["y"] = df["y"] - df["ly_log"]
LY = df.set_index(["unique_id", "ds"]).ly_log
st = pd.read_csv(a.static, dtype={"unique_id": str})
N = df.unique_id.nunique()
lo, hi = map(pd.Timestamp, a.origins.split(","))
origins = sorted(d for d in df.ds.unique() if lo <= d <= hi)
if a.limit:
    origins = origins[:a.limit]
os.makedirs(a.out, exist_ok=True)
trainer = dict(accelerator=a.device, devices=1, enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False)


def make(seed):
    common = dict(h=H, input_size=INPUT, loss=(AggMQLoss if a.loss == "agg" else MQLoss)(quantiles=[0.1, 0.5, 0.9]), max_steps=a.max_steps, learning_rate=1e-3,
                  early_stop_patience_steps=5, val_check_steps=25, scaler_type="robust", random_seed=seed, **trainer)
    if a.model == "tft":
        return TFT(hidden_size=32, n_head=4, dropout=0.1, futr_exog_list=FUTR, hist_exog_list=HIST, stat_exog_list=STAT,
                   batch_size=64, windows_batch_size=256, **common)
    return TimeXer(n_series=N, patch_len=13, hidden_size=32, n_heads=4, e_layers=1, d_ff=64, dropout=0.1,
                   hist_exog_list=LEAD if a.light else HIST + LEAD, stat_exog_list=None if a.light else STAT, batch_size=N, windows_batch_size=32,
                   inference_windows_batch_size=32, **common)


cols = ["unique_id", "ds", "y", "available_mask"] + (FUTR + HIST if a.model == "tft" else LEAD if a.light else HIST + LEAD)
for seed in map(int, a.seeds.split(",")):
    path = os.path.join(a.out, f"{a.model}_seed{seed}.csv")
    done = set(pd.read_csv(path, usecols=["origin"]).origin) if os.path.exists(path) else set()
    nf = None
    for k, o in enumerate(origins):
        if str(o.date()) in done:
            continue
        if nf is None or k % a.refit_every == 0:
            r = origins[(k // a.refit_every) * a.refit_every]
            t0 = time.time()
            nf = NeuralForecast(models=[make(seed)], freq="W-MON")
            nf.fit(df=df.loc[df.ds <= r, cols], static_df=None if (a.light and a.model == "timexer") else st, val_size=26)
            print(f"{a.model} seed {seed} fit at {r.date()} ({time.time() - t0:.0f}s)", flush=True)
        hist = df.loc[df.ds <= o, cols]
        kw = {}
        if a.model == "tft":
            fut = df.loc[(df.ds > o) & (df.ds <= o + pd.Timedelta(weeks=H)), ["unique_id", "ds"] + FUTR]
            kw["futr_df"] = fut
        p = nf.predict(df=hist, static_df=None if (a.light and a.model == "timexer") else st, **kw).reset_index()
        qc = [c for c in p.columns if c not in ("unique_id", "ds", "cutoff", "index")]
        qc = sorted(qc, key=lambda c: p[c].mean())          # the three quantile columns, low to high
        if a.target == "yoy":
            add = LY.reindex(pd.MultiIndex.from_arrays([p.unique_id, p.ds])).to_numpy()
            if np.isnan(add).any():
                raise ValueError("missing ly_log for forecast weeks")
            for c in qc:
                p[c] = p[c] + add
        if len(qc) != 3:
            raise ValueError(f"unexpected prediction columns {list(p.columns)}")
        q = {"-lo-80": qc[0], "-median": qc[1], "-hi-80": qc[2]}
        if k == 0:
            print("  prediction columns", list(p.columns), flush=True)
        out = pd.DataFrame({"origin": str(o.date()), "unique_id": p.unique_id, "ds": p.ds.dt.date.astype(str),
                            "q10": np.expm1(p[q["-lo-80"]]), "q50": np.expm1(p[q["-median"]]), "q90": np.expm1(p[q["-hi-80"]])})
        out.to_csv(path, mode="a", header=not os.path.exists(path), index=False, float_format="%.1f")
        print(f"  origin {o.date()} done", flush=True)
