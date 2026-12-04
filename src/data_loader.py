"""Download, cache, and align the four FRED inputs for the empirical model."""

import argparse
import io
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


SERIES_IDS = ("GDPC1", "GDPPOT", "PCEPI", "FEDFUNDS")
PUBLIC_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
OBSERVATIONS_API = "https://api.stlouisfed.org/fred/series/observations"


def _read_url(endpoint: str, **parameters: str) -> bytes:
    try:
        with urlopen(f"{endpoint}?{urlencode(parameters)}", timeout=12) as response:
            return response.read()
    except HTTPError as exc:
        # Keep the URL out of error messages. Its query may contain an API key.
        raise RuntimeError(f"HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(type(exc).__name__) from None


def _to_series(dates, values, series_id: str) -> pd.Series:
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y-%m-%d", errors="raise"),
                             name="observation_date")
    numeric = pd.to_numeric(pd.Series(values, dtype="object").replace(".", np.nan),
                            errors="raise")
    series = pd.Series(numeric.to_numpy(dtype=float, na_value=np.nan), index=index,
                       name=series_id).sort_index()
    if series.index.hasnans or series.index.has_duplicates or not series.notna().any():
        raise ValueError(f"Invalid or empty observations for {series_id}")
    return series


def _read_csv(source, series_id: str) -> pd.Series:
    frame = pd.read_csv(source, float_precision="round_trip")
    date_column = next((col for col in ("observation_date", "DATE", "date") if col in frame), None)
    if date_column is None or series_id not in frame:
        raise ValueError(f"FRED CSV must contain a date column and {series_id}")
    return _to_series(frame[date_column], frame[series_id], series_id)


def fetch_fred_series(
    series_ids: tuple[str, ...], start: str, end: str, cache_dir: Path,
    *, offline: bool = False, refresh: bool = False,
) -> dict[str, pd.Series]:
    """Return native-frequency series restricted to inclusive observation dates.

    Cache full series individually. Use cached snapshots by default or request
    a refresh, falling back to cache when a download fails. Try the keyed API
    first when FRED_API_KEY is set, then the public CSV endpoint.
    """
    first, last = pd.Timestamp(date.fromisoformat(start)), pd.Timestamp(date.fromisoformat(end))
    if first > last or (offline and refresh):
        raise ValueError("Use an increasing date range and choose at most one of offline or refresh")
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    result = {}
    for series_id in series_ids:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", series_id):
            raise ValueError(f"Invalid FRED series ID: {series_id!r}")
        cached_path = cache_dir / f"{series_id}.csv"
        path_exists = cached_path.is_file()
        errors = []
        series = None
        if path_exists and not refresh:
            try:
                series = _read_csv(cached_path, series_id)
                source = "cache"
            except (OSError, ValueError):
                errors.append("invalid cached CSV")
        if series is None and not offline:
            if api_key:
                try:
                    payload = json.loads(_read_url(OBSERVATIONS_API, series_id=series_id,
                                                   api_key=api_key, file_type="json"))
                    rows = payload["observations"]
                    series = _to_series([row["date"] for row in rows],
                                        [row["value"] for row in rows], series_id)
                    source = "FRED API"
                except (RuntimeError, KeyError, TypeError, ValueError) as exc:
                    errors.append(f"FRED API: {exc if isinstance(exc, RuntimeError) else 'invalid observations'}")
            if series is None:
                try:
                    series = _read_csv(io.BytesIO(_read_url(PUBLIC_CSV, id=series_id)), series_id)
                    source = "FRED public CSV"
                except (RuntimeError, ValueError) as exc:
                    errors.append(f"FRED public CSV: {exc if isinstance(exc, RuntimeError) else 'invalid observations'}")
            if series is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = cached_path.with_suffix(".csv.tmp")
                series.to_csv(temporary)
                temporary.replace(cached_path)
            elif refresh and path_exists:
                try:
                    series = _read_csv(cached_path, series_id)
                    source = "cache after refresh failed"
                except (OSError, ValueError):
                    errors.append("invalid cached CSV")
        if series is None:
            detail = "; ".join(errors) or "no cached CSV and offline mode enabled"
            raise RuntimeError(f"Could not load {series_id}: {detail}. Expected cache: {cached_path}")
        selected = series.loc[first:last].copy()
        if not selected.notna().any():
            raise ValueError(f"No observations for {series_id} between {start} and {end}")
        selected.attrs["source"] = source
        selected.attrs["cache_file"] = str(cached_path)
        result[series_id] = selected
    return result


def _quarterly(series: pd.Series, *, monthly: bool) -> pd.Series:
    observed = series.sort_index()
    index = pd.DatetimeIndex(observed.index)
    periods = index.to_period("M" if monthly else "Q-DEC")
    if periods.hasnans or periods.has_duplicates:
        raise ValueError(f"Expected one observation per native period for {series.name}")
    observed.index = periods
    if not monthly:
        return observed
    months = observed.groupby(observed.index.asfreq("Q-DEC"))
    return months.mean().where(months.count() == 3)


def prepare_quarterly_macro_data(
    raw: dict[str, pd.Series], pi_star: float, r_star: float
) -> pd.DataFrame:
    """Return complete calendar quarters with transformed states in [y, p, q] order."""
    if not np.isfinite([pi_star, r_star]).all():
        raise ValueError("Reference rates must be finite")
    if missing := set(SERIES_IDS) - raw.keys():
        raise ValueError(f"Missing FRED inputs: {', '.join(sorted(missing))}")
    quarter_series = {}
    coverage = {}
    for series_id in SERIES_IDS:
        series = raw[series_id].rename(series_id)
        valid = series.dropna()
        if valid.empty or not np.isfinite(valid).all():
            raise ValueError(f"Expected finite observations for {series_id}")
        if series_id != "FEDFUNDS" and (valid <= 0).any():
            raise ValueError(f"Expected positive levels for {series_id}")
        quarter_series[series_id] = _quarterly(series, monthly=series_id in ("PCEPI", "FEDFUNDS"))
        coverage[series_id] = {
            "first_observation": str(valid.index.min().date()),
            "last_observation": str(valid.index.max().date()),
            "observations": len(valid),
            **{key: series.attrs[key] for key in ("source", "cache_file") if key in series.attrs},
        }

    # Reindex before taking the lag so four rows always mean four calendar quarters.
    price = quarter_series["PCEPI"]
    price = price.reindex(pd.period_range(price.index.min(), price.index.max(), freq="Q-DEC"))
    inflation = 100.0 * (price / price.shift(4) - 1.0)
    first = max(series.index.min() for series in quarter_series.values())
    # Include recent partial quarters in the quality report. Potential GDP can
    # extend years into projections, so use observed-series dates for this end.
    last = max(quarter_series[key].index.max() for key in ("GDPC1", "PCEPI", "FEDFUNDS"))
    quarters = pd.period_range(first, last, freq="Q-DEC", name="quarter")
    aligned = pd.DataFrame(quarter_series, index=quarters)
    aligned["inflation_yoy"] = inflation
    complete = aligned.dropna().copy()
    if complete.empty:
        raise ValueError("There are no complete quarterly observations after alignment and the inflation lag")
    complete["y"] = 100.0 * (complete["GDPC1"] / complete["GDPPOT"] - 1.0)
    complete["p"] = complete["inflation_yoy"] - pi_star
    complete["q"] = complete["FEDFUNDS"] - (r_star + pi_star)
    result = complete[["y", "p", "q", *SERIES_IDS, "inflation_yoy"]].copy()
    result.attrs.update({
        "source_coverage": coverage,
        "excluded_quarters": {
            str(quarter): row.index[row.isna()].tolist()
            for quarter, row in aligned.loc[aligned.isna().any(axis=1)].iterrows()
        },
        "pi_star_pct": pi_star,
        "r_star_pct": r_star,
        "data_vintage": "Revised snapshot. Observation dates are not release dates.",
        "transformations": {
            "y": "100 * (GDPC1 / GDPPOT - 1)",
            "p": "100 * (quarterly mean PCEPI / its four-quarter lag - 1) - pi_star",
            "q": "quarterly mean FEDFUNDS - (r_star + pi_star)",
        },
    })
    return result


def split_quarterly_data(
    data: pd.DataFrame, train_end: str, validation_end: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split verified consecutive quarters using inclusive train and validation ends."""
    index = data.index
    if (not isinstance(index, pd.PeriodIndex) or index.freqstr != "Q-DEC" or data.empty
            or not index.equals(pd.period_range(index[0], index[-1], freq="Q-DEC"))):
        raise ValueError("Data must contain ordered, consecutive calendar quarters before splitting")
    train_cutoff = pd.Period(train_end, freq="Q-DEC")
    validation_cutoff = pd.Period(validation_end, freq="Q-DEC")
    if train_cutoff >= validation_cutoff:
        raise ValueError("Validation must end after training")
    splits = (data.loc[index <= train_cutoff], data.loc[(index > train_cutoff) & (index <= validation_cutoff)],
              data.loc[index > validation_cutoff])
    if any(part.empty for part in splits):
        raise ValueError("Training, validation, and test sets must each contain at least one quarter")
    return tuple(part.copy() for part in splits)


def data_quality_report(data: pd.DataFrame) -> dict[str, object]:
    """Summarize the processed range, internal gaps, units, and source metadata."""
    index = data.index
    expected = pd.period_range(index.min(), index.max(), freq="Q-DEC") if len(index) else index
    return {
        "first_quarter": str(index.min()) if len(index) else None,
        "last_quarter": str(index.max()) if len(index) else None,
        "quarter_count": len(index),
        "internal_missing_quarters": [str(period) for period in expected.difference(index)],
        "state_units": {"y": "percentage points", "p": "percentage points", "q": "percentage points"},
        **data.attrs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="1959-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--inflation-target", type=float, default=2.0)
    parser.add_argument("--reference-real-rate", type=float, default=1.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        raw = fetch_fred_series(SERIES_IDS, args.start, args.end, args.cache_dir,
                                offline=args.offline, refresh=args.refresh)
        data = prepare_quarterly_macro_data(raw, args.inflation_target, args.reference_real_rate)
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"FRED setup failed: {exc}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = data_quality_report(data)
    data.to_csv(args.output_dir / "us_macro_quarterly.csv")
    (args.output_dir / "us_macro_quality.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(data)} quarters ({data.index[0]} to {data.index[-1]}) to {args.output_dir}")


if __name__ == "__main__":
    main()
