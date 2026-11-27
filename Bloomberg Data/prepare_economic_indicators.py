#!/usr/bin/env python3
"""Build the monthly, revision-aware economic indicator input CSV.

Sources:
  * Chicago Fed CFNAI real-time historical workbooks:
    https://www.chicagofed.org/research/data/cfnai/historical-data
  * ALFRED PCEPILFE vintage download (Core PCE price index):
    https://alfred.stlouisfed.org/series/downloaddata?seid=PCEPILFE

The source workbook Section1All_xls.xlsx is a quarterly/annual GDP workbook and
does not contain the requested monthly core PCE series. Supply the downloaded
source files with --cfnai-files and --pce-alfred-zip when rebuilding this CSV.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook


FIELDS = [
    "source",
    "series",
    "observation_month",
    "release_date",
    "available_date",
    "vintage_date",
    "value",
]


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Cannot parse date {value!r}")


def _month_start(value) -> date:
    parsed = _as_date(value)
    return date(parsed.year, parsed.month, 1)


def _number(value):
    if value is None or str(value).strip() in {"", "#N/A", "NA", "N/A"}:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _append_record(records, source, series, observation_month, available_date, value):
    observation_month = _month_start(observation_month)
    available_date = _as_date(available_date)
    if observation_month > available_date:
        raise ValueError(
            f"Observation {observation_month} is later than its available date {available_date}"
        )
    records.append(
        (
            source,
            series,
            observation_month.isoformat(),
            available_date.isoformat(),
            available_date.isoformat(),
            available_date.isoformat(),
            float(value),
        )
    )


def _extract_cfnai(paths: list[Path], records: list[tuple]) -> None:
    source = "Chicago Fed CFNAI real-time historical data"
    seen_release_dates: set[date] = set()

    for path in paths:
        workbook = load_workbook(path, read_only=True, data_only=True)
        if "cfnai_realtime" not in workbook.sheetnames or "release_dates" not in workbook.sheetnames:
            raise ValueError(f"Expected CFNAI real-time sheets are missing from {path}")

        data_sheet = workbook["cfnai_realtime"]
        data_rows = list(data_sheet.iter_rows(values_only=True))
        if not data_rows:
            raise ValueError(f"CFNAI data sheet is empty: {path}")
        header_to_column = {
            str(value).strip(): column
            for column, value in enumerate(data_rows[0])
            if value is not None and str(value).strip()
        }

        release_rows = list(workbook["release_dates"].iter_rows(values_only=True))
        header_row = next(
            (
                index
                for index, row in enumerate(release_rows)
                if len(row) >= 2 and row[0] == "release_date" and row[1] == "cfnai_month"
            ),
            None,
        )
        if header_row is None:
            raise ValueError(f"Could not locate release-date metadata in {path}")

        observation_months = [_month_start(row[0]) for row in data_rows[1:] if row and row[0] is not None]
        value_rows = [row for row in data_rows[1:] if row and row[0] is not None]
        for release_row in release_rows[header_row + 1 :]:
            if len(release_row) < 2 or release_row[0] is None or release_row[1] is None:
                continue
            release_date = _as_date(release_row[0])
            analysis_month = _month_start(release_row[1])

            # The Chicago Fed vintage columns pair CFNAI with CFNAI-MA3.
            # Select only the raw monthly CFNAI column for the analysis month.
            header = f"CF{analysis_month.month}{analysis_month.year}"
            column = header_to_column.get(header)
            if column is None:
                # The 2019-present workbook repeats the January 2019 release
                # metadata from the prior workbook without repeating its data column.
                if release_date in seen_release_dates:
                    continue
                raise ValueError(f"No raw CFNAI vintage column {header!r} in {path}")
            if release_date in seen_release_dates:
                continue

            for observation_month, value_row in zip(observation_months, value_rows):
                value = _number(value_row[column]) if column < len(value_row) else None
                if value is not None:
                    _append_record(records, source, "CFNAI", observation_month, release_date, value)
            seen_release_dates.add(release_date)

        workbook.close()


def _extract_core_pce(path: Path, records: list[tuple]) -> None:
    source = "ALFRED PCEPILFE"
    with ZipFile(path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected one vintage CSV in {path}; found {csv_names}")
        with archive.open(csv_names[0]) as zipped_csv:
            reader = csv.reader(io.TextIOWrapper(zipped_csv, encoding="utf-8-sig", newline=""))
            header = next(reader)
            vintage_columns = []
            for column, name in enumerate(header[1:], start=1):
                match = re.fullmatch(r"PCEPILFE_(\d{8})", name.strip())
                if not match:
                    raise ValueError(f"Unexpected PCEPILFE vintage column {name!r}")
                vintage_date = datetime.strptime(match.group(1), "%Y%m%d").date()
                vintage_columns.append((column, vintage_date))

            months = []
            vintage_values = [[] for _ in vintage_columns]
            for row in reader:
                if not row or not row[0].strip():
                    continue
                months.append(_month_start(row[0]))
                for j, (column, _) in enumerate(vintage_columns):
                    vintage_values[j].append(_number(row[column]) if column < len(row) else None)

    month_ordinals = [month.year * 12 + month.month for month in months]
    for (column, vintage_date), values in zip(vintage_columns, vintage_values):
        for index, (observation_month, current_index) in enumerate(zip(months, values)):
            if current_index is not None:
                _append_record(
                    records,
                    source,
                    "Core PCE price index (PCEPILFE)",
                    observation_month,
                    vintage_date,
                    current_index,
                )

            prior_index = index - 3
            if (
                current_index is None
                or prior_index < 0
                or month_ordinals[index] - month_ordinals[prior_index] != 3
            ):
                continue
            three_months_prior = values[prior_index]
            if three_months_prior is None or three_months_prior <= 0:
                continue

            annualized = 100.0 * ((current_index / three_months_prior) ** 4 - 1.0)
            if not math.isfinite(annualized):
                raise ValueError(f"Nonfinite Core PCE inflation for {observation_month} / {vintage_date}")
            _append_record(
                records,
                source,
                "Core PCE 3-month annualized (%)",
                observation_month,
                vintage_date,
                annualized,
            )


def build(cfnai_files: list[Path], pce_zip: Path, output: Path) -> None:
    records: list[tuple] = []
    _extract_cfnai(cfnai_files, records)
    _extract_core_pce(pce_zip, records)
    records.sort(key=lambda row: (row[1], row[5], row[2]))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for row in records:
            writer.writerow([*row[:-1], format(row[-1], ".15g")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfnai-files", nargs=3, type=Path, required=True)
    parser.add_argument("--pce-alfred-zip", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("economic_indicators_vintages.csv"),
    )
    args = parser.parse_args()
    build(args.cfnai_files, args.pce_alfred_zip, args.output)


if __name__ == "__main__":
    main()
