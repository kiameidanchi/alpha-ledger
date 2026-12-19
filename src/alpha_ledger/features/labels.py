"""Prediction targets. Labels are the only place future data is allowed.

For a row dated t (known at the close of t):

* ``y_ret``  : log return from close t to close t+1
* ``y_up``   : 1 if y_ret > 0
* ``y_var1`` : variance proxy of day t+1 (overnight gap^2 + Garman-Klass)
* ``y_var5`` : mean variance proxy over days t+1 .. t+5

``label_end`` holds the last date each row's longest label depends on, which
is what the purging logic uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = {"y_up": 1, "y_ret": 1, "y_var1": 1, "y_var5": 5}


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["ticker", "date"]).copy()
    g = out.groupby("ticker", sort=False)
    out["y_ret"] = g["r1"].shift(-1)
    out["y_up"] = (out["y_ret"] > 0).astype(float)
    out.loc[out["y_ret"].isna(), "y_up"] = np.nan
    out["y_var1"] = g["var_d"].shift(-1)
    fwd = [g["var_d"].shift(-k) for k in range(1, 6)]
    out["y_var5"] = pd.concat(fwd, axis=1).mean(axis=1, skipna=False)
    out["label_end"] = g["date"].shift(-5)
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)
