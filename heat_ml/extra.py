"""추가 피처 (재현, config/extra_plan.yaml): 반년 전 방문 변화의 반대(rev_yoy26/39), 음식점 개업 증가(open_yoy).

사용: panel = with_mixins(panel, ExtraMixin); panel.extra_cols = [...]; panel.opens = <week_end × unit 개업 수>
조건 문자열에 "+rev_yoy26+rev_yoy39" 또는 "+open_yoy"를 붙인다(열 이름 그대로).
"""
import numpy as np
import pandas as pd

from .data import WEEK

EXTRA_COLUMNS = ("rev_yoy26", "rev_yoy39", "open_yoy")
OPEN_DELAY = 5


def _lshare(wide):
    s = wide.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(s / s.sum())
    return r.replace([np.inf, -np.inf], np.nan)


def extra_features(history, opens, origin, permute=None):
    """history: 보정 방문(o까지, week_end × unit). opens: 개업 수(week_end × unit)."""
    out = pd.DataFrame(index=history.columns)
    h = history.loc[:origin]
    for L in (26, 39):
        end = origin - L * WEEK
        cur = h.loc[end - 12 * WEEK:end]
        pri = h.loc[end - 64 * WEEK:end - 52 * WEEK]
        ok = len(cur) == 13 and len(pri) == 13
        out[f"rev_yoy{L}"] = -(_lshare(cur) - _lshare(pri)) if ok else np.nan
    if opens is not None:
        c = origin - OPEN_DELAY * WEEK
        o = opens.reindex(columns=history.columns).fillna(0)
        cur = o.loc[c - 12 * WEEK:c] if c - 12 * WEEK >= o.index[0] else None
        pri = o.loc[c - 64 * WEEK:c - 52 * WEEK] if c - 64 * WEEK >= o.index[0] else None
        if cur is not None and pri is not None and len(cur) == 13 and len(pri) == 13:
            out["open_yoy"] = _lshare(cur + 1 / 13) - _lshare(pri + 1 / 13)
        else:
            out["open_yoy"] = np.nan
        out.attrs["last_open_week"] = c
    return out


def load_opens(path, permute_seed=None, permute_units=None):
    t = pd.read_csv(path, dtype={"unit": str}, parse_dates=["week_end"])
    wide = t.pivot(index="week_end", columns="unit", values="opens").fillna(0)
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="7D"), fill_value=0)
    if permute_seed is not None:
        units = [u for u in permute_units if u in wide.columns]
        wide = wide.rename(columns=dict(zip(units, np.random.default_rng(permute_seed).permutation(units))))
    return wide


class ExtraMixin:
    def examples(self, origins, label_cutoff=None):
        frames = []
        for origin in origins:
            frame = super().examples([origin], label_cutoff)
            if frame.empty:
                frames.append(frame)
                continue
            f = extra_features(self.corrected(origin), getattr(self, "opens", None), origin)
            if "last_open_week" in f.attrs:
                assert f.attrs["last_open_week"] <= origin - OPEN_DELAY * WEEK
            sub = f.reindex(frame.unit)
            for c in self.extra_cols:
                frame[c] = sub[c].to_numpy()
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)
