"""Forecasts stay in the physical range of their target (decision #59)."""

from __future__ import annotations

import pandas as pd

from gridsense.models.forecast import clip_to_range


def test_share_is_capped_to_0_100() -> None:
    fc = pd.DataFrame({"p10": [-2.0, 95.0], "p50": [3.0, 100.036], "p90": [8.0, 104.0]})
    out = clip_to_range(fc, "ren_share")
    assert out["p50"].tolist() == [3.0, 100.0]
    assert out["p10"].min() == 0.0 and out["p90"].max() == 100.0
    assert fc["p50"].iloc[1] == 100.036  # input untouched


def test_prices_are_not_clipped() -> None:
    fc = pd.DataFrame({"p10": [-150.0], "p50": [-20.0], "p90": [900.0]})
    pd.testing.assert_frame_equal(clip_to_range(fc, "price"), fc)
