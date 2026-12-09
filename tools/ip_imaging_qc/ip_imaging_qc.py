#!/usr/bin/env python
#### Written by Kresimir Bestak and Florian Wuennemann and released under the MIT license.
#### Summarizes imaging QC metrics (segmented objects, detected points, size filtering)
#### into a single table row that is consumable by MultiQC (custom content).

import argparse
import os
import os.path

import numpy as np
import pandas as pd

## Column order of the output table; the first column is the row/sample
## identifier used by MultiQC
COLUMNS = [
    "sample_id",
    "method",
    "n_objects",
    "area_mean",
    "n_points",
    "n_points_excluded",
    "n_points_assigned",
    "points_assigned_percent",
    "points_assigned_per_object",
    "labels_total",
    "labels_below_min",
    "labels_above_max",
]


def read_table(path):
    ## Read a delimited table with a header line, auto-detecting the delimiter
    ## (comma- and tab-separated tables are both supported)
    return pd.read_csv(path, sep=None, engine="python")


def resolve_column(table, token, what):
    ## data_column parameters arrive as 1-based column numbers (as strings);
    ## a non-numeric token is treated as a column name
    if str(token).isdigit():
        number = int(token)
        if number < 1 or number > len(table.columns):
            raise ValueError(f"Selected {what} column number {number} is out of range (1-{len(table.columns)})")
        return table.columns[number - 1]
    if token not in table.columns:
        raise ValueError(f"{what} column '{token}' not found in the table")
    return token


def summarize_objects(objects, area_column):
    ## Number of segmented objects (table rows) and, if requested, the mean of
    ## the selected area column
    metrics = {"n_objects": len(objects), "area_mean": np.nan}
    if area_column:
        area_column = resolve_column(objects, area_column, "area")
        metrics["area_mean"] = round(float(objects[area_column].mean()), 2)
    return metrics


def summarize_points(points, assignment_column, exclusion_column, exclusion_value):
    ## Number of detected points (table rows), optionally excluding flagged
    ## rows, and optionally the number of points assigned to an object
    ## (assignment column with 0 marking unassigned points)
    metrics = {
        "n_points": len(points),
        "n_points_excluded": 0,
        "n_points_assigned": np.nan,
        "points_assigned_percent": np.nan,
        "points_assigned_per_object": np.nan,
    }
    if exclusion_column:
        if not exclusion_value:
            raise ValueError("An exclusion value is required when an exclusion column is selected")
        exclusion_column = resolve_column(points, exclusion_column, "exclusion")
        excluded = points[exclusion_column].astype(str).str.contains(exclusion_value, regex=False)
        metrics["n_points_excluded"] = int(excluded.sum())
        points = points[~excluded]
        metrics["n_points"] = len(points)
    if assignment_column:
        assignment_column = resolve_column(points, assignment_column, "assignment")
        assignments = pd.to_numeric(points[assignment_column], errors="coerce").fillna(0)
        metrics["n_points_assigned"] = int((assignments != 0).sum())
        if metrics["n_points"]:
            metrics["points_assigned_percent"] = round(metrics["n_points_assigned"] / metrics["n_points"] * 100, 2)
    return metrics


def summarize_filterqc(filterqc):
    ## Object counts from a size-filter QC table, as written by the Mask
    ## filter tool; if the table holds several rows (e.g. before/after
    ## filtering), the last row is taken
    required = ["total_labels", "below_min_area", "above_max_area"]
    missing = [column for column in required if column not in filterqc.columns]
    if missing:
        raise ValueError(f"Missing column(s) in the size-filter QC table: {missing}")
    last_row = filterqc.iloc[-1]
    return {
        "labels_total": int(last_row["total_labels"]),
        "labels_below_min": int(last_row["below_min_area"]),
        "labels_above_max": int(last_row["above_max_area"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", "--objects", help="Objects table with one row per segmented object (header line required).")
    parser.add_argument("-a", "--area_column", help="Name of the objects-table column holding object areas.")
    parser.add_argument("-p", "--points", help="Points table with one row per detected point (header line required).")
    parser.add_argument("-s", "--assignment_column", help="Name of the points-table column holding object assignments (0 = unassigned).")
    parser.add_argument("-x", "--exclusion_column", help="Name of the points-table column used to flag rows that should be excluded.")
    parser.add_argument("-v", "--exclusion_value", help="Rows whose exclusion column contains this value are counted separately and excluded from the other point statistics.")
    parser.add_argument("-f", "--filterqc", help="Size-filter QC table, as written by the Mask filter tool.")
    parser.add_argument("-d", "--sample_id", help="Sample ID (defaults to the name of the first provided dataset).")
    parser.add_argument("-m", "--method", default="", help="Optional label of the method that produced the data (e.g. the segmentation tool).")
    parser.add_argument("-o", "--outdir", help="Output directory.")
    parser.add_argument("--version", action="version", version="0.1.0")
    args = parser.parse_args()

    if not (args.objects or args.points or args.filterqc):
        parser.error("At least one of --objects, --points or --filterqc is required")

    ## Default the sample ID to the first provided dataset
    if not args.sample_id:
        args.sample_id = args.objects or args.points or args.filterqc

    ## Normalize the sample ID: strip any path and extension (e.g. from dataset names)
    if args.sample_id:
        args.sample_id = os.path.splitext(os.path.basename(args.sample_id))[0]

    row = {"sample_id": args.sample_id + ("_" + args.method if args.method else ""), "method": args.method}
    if args.objects:
        row.update(summarize_objects(read_table(args.objects), args.area_column))
    if args.points:
        row.update(summarize_points(read_table(args.points), args.assignment_column, args.exclusion_column, args.exclusion_value))
    if args.filterqc:
        row.update(summarize_filterqc(read_table(args.filterqc)))
    if args.objects and "n_points_assigned" in row and not np.isnan(row["n_points_assigned"]):
        ## Points assigned per object is only defined when both counts are known
        row["points_assigned_per_object"] = round(row["n_points_assigned"] / row["n_objects"], 2) if row["n_objects"] else np.nan

    summary_df = pd.DataFrame(columns=COLUMNS)
    summary_df.loc[0] = [row.get(column, np.nan) for column in COLUMNS]
    os.makedirs(args.outdir, exist_ok=True)
    summary_df.to_csv(os.path.join(args.outdir, "imaging_qc.tsv"), sep="\t", header=True, index=False)
    print(f"QC summary written for sample {row['sample_id']}")
