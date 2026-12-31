import numpy as np
import pandas as pd

from data.data_loader import build_panel, identity_requests


def test_a_return_needs_both_closes_and_membership_ends_before_the_end_date():
    sessions = pd.bdate_range("2020-01-01", periods=5)
    close = pd.Series([10.0, 11.0, 12.1], index=sessions[[0, 1, 3]])
    securities = {"id": {"close": close, "source": "massive", "note": "", "tickers": ["AAA"],
                         "intervals": [(sessions[1], sessions[3])]}}
    panel = build_panel(securities, sessions, [])
    values = panel.returns["AAA"].to_numpy()
    assert values.size == 4
    assert values[0] == np.float64(11.0 / 10.0 - 1.0)
    assert np.isnan(values[1:]).all()
    assert panel.member["AAA"].tolist() == [True, True, False, False]


def test_identity_date_lies_inside_the_membership_interval():
    membership = pd.DataFrame({
        "ticker": ["OLD", "NEW", "GONE"],
        "start_date": pd.to_datetime(["1996-01-02", "2024-06-03", "1996-01-02"]),
        "end_date": pd.to_datetime(["2008-09-15", None, "1999-01-04"]),
    })
    table = identity_requests(membership, "2000-12-21", "2025-12-22")
    assert table["ticker"].tolist() == ["OLD", "NEW"]
    assert table["identity_date"].tolist() == list(pd.to_datetime(["2008-09-05", "2025-12-22"]))
