"""Lock-time metrics for the start-prior experiment (KDD E1). They are computed from prediction files outside the scorer
(metrics.py / scoring.py and the recorded scorer hash are unchanged).

All functions take the Top-1 point errors at the reference seconds of one window (`err`, metres; NaN = no prediction at
that second) and the reference times relative to the window start (`t_rel`, seconds). A missing prediction counts as
outside every radius, and a window without any output is never locked: failures stay in the denominator.

  lock_s(err, t_rel, r)      first reference second from which the error stays within r until the window ends;
                             +inf if the window ends outside r or there is no output
  acq_s(err, t_rel, r, n)    first reference second that starts n consecutive reference seconds within r (default
                             100 m, 30 seconds); +inf if there is none. Unlike lock_s it does not look at the rest of
                             the window, so it does not depend on the window length
  start_err_m(err)           error at the first reference second (+inf if there is no prediction there)
"""
from __future__ import annotations

import numpy as np

LOCK_RADII_M = (100.0, 50.0)
ACQ_RADIUS_M = 100.0
ACQ_HOLD_N = 30


def _miss_inf(err):
    e = np.asarray(err, dtype=float)
    return np.where(np.isfinite(e), e, np.inf)


def lock_s(err, t_rel, r):
    e = _miss_inf(err)
    if len(e) == 0 or e[-1] > r:
        return float("inf")
    beyond = np.flatnonzero(e > r)
    i = int(beyond[-1]) + 1 if len(beyond) else 0
    return float(np.asarray(t_rel, dtype=float)[i])


def acq_s(err, t_rel, r=ACQ_RADIUS_M, hold_n=ACQ_HOLD_N):
    e = _miss_inf(err)
    n = len(e)
    if n < hold_n:
        return float("inf")
    inside = e <= r
    run = np.zeros(n + 1, dtype=np.int64)              # run[i] = consecutive points within r starting at i
    for i in range(n - 1, -1, -1):
        run[i] = run[i + 1] + 1 if inside[i] else 0
    hit = np.flatnonzero(run[:n] >= hold_n)
    return float(np.asarray(t_rel, dtype=float)[hit[0]]) if len(hit) else float("inf")


def start_err_m(err):
    e = _miss_inf(err)
    return float(e[0]) if len(e) else float("inf")


def lock_summary(err, t_rel):
    """Per-window dictionary: lock100_s, lock50_s, acq100_s, start_err_m, start_within_100."""
    s0 = start_err_m(err)
    out = {f"lock{int(r)}_s": lock_s(err, t_rel, r) for r in LOCK_RADII_M}
    out["acq100_s"] = acq_s(err, t_rel)
    out["start_err_m"] = s0
    out["start_within_100"] = bool(s0 <= 100.0)
    return out


def no_output_summary():
    """The summary of a window for which the method wrote no prediction at all."""
    return lock_summary(np.zeros(0), np.zeros(0))


def share_by_time(values_s, t_grid):
    """Share of windows whose lock / acquisition time is at or before each t of `t_grid` (+inf never counts)."""
    v = np.sort(np.asarray(values_s, dtype=float))
    if len(v) == 0:
        return np.full(len(t_grid), np.nan)
    return np.searchsorted(v, np.asarray(t_grid, dtype=float), side="right") / len(v)
