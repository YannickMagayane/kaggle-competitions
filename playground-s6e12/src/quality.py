"""Data quality and drift report with iragi (https://pypi.org/project/iragi/)."""
import json

import iragi
import pandas as pd
from iragi.scan.engine import scan_dataframe

from common import ROOT, TARGET

train = pd.read_csv(ROOT / "data/train.csv").drop(columns=["id", TARGET])
test = pd.read_csv(ROOT / "data/test.csv").drop(columns="id")
before, after = scan_dataframe(train), scan_dataframe(test)
for name, result in (("train", before), ("test", after)):
    missing = result.missing_values_count
    print(f"{name}: {result.row_count} rows | {result.column_count} columns | quality {result.quality_score.total_score:.1f}/100 | missing {missing} | duplicates {result.duplicate_rows_count}")
drift = iragi.compare_scans(before, after)
print("quality delta:", round(drift.score_delta, 2), "| missing delta:", drift.missing_delta)
print("drifted columns:", drift.drifted_columns)
print("summary:", drift.summary)
contract = iragi.DataContract()
for column in train.columns:
    contract = contract.require_not_null(column)
for column in [c for c in train.columns if c.endswith("_score")]:
    contract = contract.require_range(column, min_val=0, max_val=10)
for name, frame in (("train", train), ("test", test)):
    print(f"{name} contract violations:", json.dumps([f"{v.rule} {v.column}: {v.detail}" for v in iragi.validate_contract(frame, contract)]))
