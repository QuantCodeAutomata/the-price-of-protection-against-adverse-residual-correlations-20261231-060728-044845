"""Point-in-time S&P 500 membership and dividend-adjusted daily closes.

Bars come from the QuantX Dataloader REST API. Index membership comes from the
public constituent history of https://github.com/fja05680/sp500 (MIT licence),
pinned to one commit. Downloads are cached outside the repository.
"""

import io
import logging
import os
import pickle
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/"
    "6dbde3d1160add8a45ce407d226929854229f8c9/"
) + quote("S&P 500 Ticker Intervals.csv")
CACHE_DIR = Path(tempfile.gettempdir()) / "sp500_protection_cache"
CALENDAR_TICKER = "SPY"
MAX_PARALLEL = 4
RETRY_STATUSES = {429, 500, 502, 503, 504}
NO_DATA_MESSAGES = ("no data available", "no ticker record")
# A Yahoo series is accepted only if it agrees with the Massive series of the same
# identity on their common dates.
MATCH_MIN_COMMON = 20
MATCH_MAX_MEDIAN_ABS_DIFF = 0.002
MATCH_CLOSE_RETURN_DIFF = 0.01
MATCH_MIN_CLOSE_SHARE = 0.95

LOGGER = logging.getLogger(__name__)


class DataloaderError(RuntimeError):
    """A failed Dataloader request (credentials, request, provider or schema)."""


class NoDataError(DataloaderError):
    """The provider holds no bars for the requested identity and period."""


class MarketPanel(NamedTuple):
    """Daily panel on the exchange calendar.

    Attributes:
        returns: simple total returns (sessions x security), NaN where missing.
        member: True where the security is an index member at that close.
        securities: one row per security with its tickers, source and data span.
        skipped: membership intervals without usable data, with the reason.
    """

    returns: pd.DataFrame
    member: pd.DataFrame
    securities: pd.DataFrame
    skipped: pd.DataFrame


def _headers(route: str) -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {dataloader_key}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = massive_key
    return headers


def _request(method: str, route: str, body: dict | None = None) -> dict:
    """One Dataloader call with bounded retries of transient failures."""
    headers = _headers(route)
    attempts = 5
    for attempt in range(attempts):
        try:
            # Market data: QuantX Dataloader — https://quantx.limex.pro/
            #
            # Price history in this project is loaded through the QuantX Dataloader, a
            # research-ready market-data service available through a REST API and as an
            # MCP server for AI agents. It is built on market data from Massive
            # (https://massive.com/) and prepares every stock history for backtesting:
            #   - prices adjusted for dividends, ready for total-return research;
            #   - one continuous history when a company changes its ticker;
            #   - clean separation when a ticker has belonged to different companies;
            #   - careful corporate-action handling and fine-grained data polishing.
            #
            # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
            # MASSIVE_API_KEY at https://massive.com/.
            response = requests.request(
                method, API_ROOT + route, json=body, headers=headers, timeout=900
            )
        except requests.ConnectionError as exc:
            if attempt == attempts - 1:
                raise DataloaderError(f"{route}: connection failed: {exc}") from exc
            time.sleep(5 * 2**attempt)
            continue
        if response.status_code == 200:
            return response.json()
        text = response.text[:500]
        if any(message in text for message in NO_DATA_MESSAGES):
            raise NoDataError(text)
        if response.status_code not in RETRY_STATUSES or attempt == attempts - 1:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    raise DataloaderError(f"{route}: HTTP {response.status_code}: {text}")


def _stored_bars(result: dict, start: str, end: str) -> pd.DataFrame:
    """Download the CSV export of a result that was not returned inline."""
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": "bars",
        "dataset_name": "ohlcv",
        "timeframe": "1d",
        "start_date": start,
        "end_date": end,
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def fetch_close(
    ticker: str, identity_date: str, start: str, end: str, yahoo_backstop: bool
) -> tuple[pd.Series, dict]:
    """Dividend-adjusted daily closes of the security behind ``ticker``.

    Args:
        ticker: symbol as of ``identity_date``.
        identity_date: date on which the symbol identifies the security.
        start: first date of the window (inclusive).
        end: last date of the window (inclusive).
        yahoo_backstop: allow the Yahoo series when Massive has fewer bars.

    Returns:
        Closes indexed by New York trading date and the ``ticker_details`` entry.
    """
    result = _request("POST", "/fetch-ohlcvs", {
        "tickers": [ticker],
        "timeframe": "1d",
        "start_date": start,
        "end_date": end,
        "source": "massive",
        "adjust_dividends": True,
        "identity_date": identity_date,
        "yahoo_backstop": yahoo_backstop,
    })["result"]
    detail = result["ticker_details"][0]
    if detail.get("error"):
        raise NoDataError(str(detail["error"]))
    if result.get("data_stored"):
        wide = _stored_bars(result, start, end)
    else:
        wide = pd.DataFrame(result["ohlcv_df"]["rows"])
    close_columns = [c for c in wide.columns if c == "close" or c.endswith("_close")]
    if len(close_columns) != 1 or "timestamp" not in wide.columns:
        raise DataloaderError(f"{ticker}: unexpected columns {list(wide.columns)}")
    stamps = pd.to_datetime(wide["timestamp"], utc=True).dt.tz_convert("America/New_York")
    dates = pd.DatetimeIndex(stamps.dt.normalize().dt.tz_localize(None))
    close = pd.Series(wide[close_columns[0]].to_numpy(float), index=dates, name=ticker)
    close = close.dropna().sort_index()
    if close.index.has_duplicates or close.empty:
        raise DataloaderError(f"{ticker}: empty or duplicated bars")
    return close, detail


def _series_agree(first: pd.Series, second: pd.Series) -> bool:
    """Whether two close series describe the same security on their common dates."""
    joint = pd.concat([first.pct_change(), second.pct_change()], axis=1, join="inner")
    joint = joint.replace([np.inf, -np.inf], np.nan).dropna()
    if len(joint) < MATCH_MIN_COMMON:
        return False
    # Order statistics, because the two sources treat spin-off days differently.
    difference = (joint.iloc[:, 0] - joint.iloc[:, 1]).abs()
    return bool(
        difference.median() <= MATCH_MAX_MEDIAN_ABS_DIFF
        and (difference < MATCH_CLOSE_RETURN_DIFF).mean() >= MATCH_MIN_CLOSE_SHARE
    )


def _download_security(ticker: str, identity_date: str, start: str, end: str) -> dict:
    """Closes of one identity, using Yahoo history only when it is verified."""
    try:
        close, detail = fetch_close(ticker, identity_date, start, end, True)
    except NoDataError:
        return {"close": None, "reason": "no data for the identity in the period"}
    source, note = detail.get("data_source"), ""
    if source == "yahoo":
        try:
            massive, massive_detail = fetch_close(ticker, identity_date, start, end, False)
        except NoDataError:
            return {"close": None, "reason": "Yahoo series without a Massive record of the identity"}
        if _series_agree(close, massive):
            detail = {**detail, "security_id": massive_detail.get("security_id")}
        else:
            close, detail, source = massive, massive_detail, "massive"
            note = "Yahoo series rejected: differs from the Massive series"
    security_id = detail.get("security_id")
    key = security_id or f"{ticker}|{close.index[-1]:%Y-%m-%d}"
    return {"close": close, "key": key, "source": source, "note": note, "reason": ""}


def load_security(
    ticker: str, identity_date: str, start: str, end: str, cache_dir: Path = CACHE_DIR
) -> dict:
    """Cached version of the download of one (ticker, identity date) pair."""
    path = cache_dir / "securities" / f"{ticker}_{identity_date}_{start}_{end}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    record = _download_security(ticker, identity_date, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(record))
    return record


def load_membership(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Membership intervals: ticker, start_date, end_date (first day outside)."""
    path = cache_dir / "membership.csv"
    if not path.exists():
        response = requests.get(MEMBERSHIP_URL, timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    table = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    missing = {"ticker", "start_date", "end_date"} - set(table.columns)
    if missing:
        raise DataloaderError(f"membership file lacks columns {missing}")
    return table


def identity_requests(
    membership: pd.DataFrame, first_member_date: str, end: str
) -> pd.DataFrame:
    """Intervals overlapping the window, each with its identity date.

    The identity date lies inside the membership interval, shortly before its end,
    so that renamed and delisted securities resolve to the historical member.
    """
    first, last = pd.Timestamp(first_member_date), pd.Timestamp(end)
    rows = membership[
        (membership["start_date"] <= last)
        & (membership["end_date"].isna() | (membership["end_date"] > first))
    ].copy()
    shortly_before_end = rows["end_date"] - pd.Timedelta(days=10)
    identity = shortly_before_end.where(shortly_before_end > rows["start_date"], rows["start_date"])
    rows["identity_date"] = identity.where(rows["end_date"].notna(), last).clip(upper=last)
    return rows.reset_index(drop=True)


def load_calendar(start: str, end: str, cache_dir: Path = CACHE_DIR) -> pd.DatetimeIndex:
    """Exchange sessions, taken from the bars of an S&P 500 ETF."""
    record = load_security(CALENDAR_TICKER, end, start, end, cache_dir)
    if record["close"] is None:
        raise DataloaderError(f"calendar ticker failed: {record['reason']}")
    return pd.DatetimeIndex(record["close"].index)


def _merge_securities(requests_table: pd.DataFrame, records: list[dict]) -> tuple[dict, list]:
    """Group intervals by security; keep the longest close series of each."""
    securities: dict[str, dict] = {}
    skipped = []
    for row, record in zip(requests_table.itertuples(), records):
        if record["close"] is None:
            skipped.append({"ticker": row.ticker, "start_date": row.start_date,
                            "end_date": row.end_date, "reason": record["reason"]})
            continue
        entry = securities.setdefault(record["key"], {
            "close": record["close"], "source": record["source"],
            "note": record["note"], "tickers": [], "intervals": [],
        })
        if len(record["close"]) > len(entry["close"]):
            entry.update(close=record["close"], source=record["source"], note=record["note"])
        entry["tickers"].append(row.ticker)
        entry["intervals"].append((row.start_date, row.end_date))
    return securities, skipped


def build_panel(securities: dict, sessions: pd.DatetimeIndex, skipped: list) -> MarketPanel:
    """Align closes on the calendar; a return needs both neighbouring closes."""
    names, closes, member, rows = [], [], [], []
    ordered = sorted(securities.items(), key=lambda item: (item[1]["tickers"][-1], item[0]))
    for _, entry in ordered:
        name = entry["tickers"][-1]
        while name in names:
            name += "+"
        close = entry["close"].reindex(sessions)
        flags = np.zeros(len(sessions), dtype=bool)
        for start_date, end_date in entry["intervals"]:
            inside = sessions >= start_date
            if pd.notna(end_date):
                inside &= sessions < end_date
            flags |= inside
        names.append(name)
        closes.append(close.to_numpy())
        member.append(flags)
        rows.append({
            "security": name, "tickers": "/".join(dict.fromkeys(entry["tickers"])),
            "data_source": entry["source"], "note": entry["note"],
            "first_bar": entry["close"].index[0], "last_bar": entry["close"].index[-1],
        })
    prices = np.column_stack(closes)
    returns = prices[1:] / prices[:-1] - 1.0
    index = sessions[1:]
    return MarketPanel(
        returns=pd.DataFrame(returns, index=index, columns=names),
        member=pd.DataFrame(np.column_stack(member)[1:], index=index, columns=names),
        securities=pd.DataFrame(rows),
        skipped=pd.DataFrame(skipped, columns=["ticker", "start_date", "end_date", "reason"]),
    )


def load_market_panel(
    price_start: str,
    end: str,
    tickers: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> MarketPanel:
    """Returns and membership of every S&P 500 constituent over the window.

    Args:
        price_start: first close needed (the session before the first return).
        end: last session of the window.
        tickers: restrict the membership file to these symbols (for tests).
        cache_dir: directory outside the repository for downloads.
    """
    membership = load_membership(cache_dir)
    if tickers is not None:
        membership = membership[membership["ticker"].isin(tickers)]
    table = identity_requests(membership, price_start, end)
    if table.empty:
        raise DataloaderError("no membership interval overlaps the window")
    sessions = load_calendar(price_start, end, cache_dir)

    def load(row: tuple) -> dict:
        return load_security(row.ticker, f"{row.identity_date:%Y-%m-%d}",
                             price_start, end, cache_dir)

    records = []
    started = time.time()
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        for count, record in enumerate(pool.map(load, table.itertuples()), 1):
            records.append(record)
            if count % 100 == 0:
                LOGGER.info("loaded %d/%d intervals in %.0fs", count, len(table),
                            time.time() - started)
    securities, skipped = _merge_securities(table, records)
    if not securities:
        raise DataloaderError(f"no security loaded: {skipped[:5]}")
    return build_panel(securities, sessions, skipped)
