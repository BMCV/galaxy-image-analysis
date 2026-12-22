#!/usr/bin/env python
# Written for the Biomedical Computer Vision Group (BMCV), Heidelberg University.
# Assigns detections (points) to the labels of a label map: performs a
# point-to-label look-up and appends the label of the point as an extra
# column, preserving all input columns. Optionally produces a count matrix
# of the detections per label and category.

import argparse
import math

import giatools
import giatools.pandas
import numpy as np
import pandas as pd


def resolve_column(table, token, what):
    """Resolve a Galaxy ``data_column`` value to a column name of the table.

    Galaxy may pass a 1-based column number (as a string) or a column header
    name. Numeric tokens are validated against the table width; non-numeric
    tokens are resolved with :func:`giatools.pandas.find_column`.
    """
    token = str(token)
    if token.isdigit():
        number = int(token)
        if number < 1 or number > len(table.columns):
            raise ValueError(f"Selected {what} column number {number} is out of range (1-{len(table.columns)})")
        return table.columns[number - 1]
    try:
        return giatools.pandas.find_column(table, [token])
    except KeyError as exc:
        raise ValueError(f"{what} column '{token}' not found in the table") from exc


def lookup_labels(label_image, x_values, y_values):
    # Look up the label at each point; points outside the image (or with
    # invalid coordinates) are assigned the background label 0
    height, width = label_image.shape
    labels = list()
    for x, y in zip(x_values, y_values):
        try:
            x_int = int(math.floor(float(x) + 0.5))  # round to nearest pixel, halves up
            y_int = int(math.floor(float(y) + 0.5))
        except (TypeError, ValueError, OverflowError):
            labels.append(0)
            continue
        if 0 <= x_int < width and 0 <= y_int < height:
            try:
                labels.append(int(label_image[y_int, x_int]))
            except (TypeError, ValueError):  # non-finite label values
                labels.append(0)
        else:
            labels.append(0)
    return np.asarray(labels, dtype=np.int64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--label_map", required=True, help="Label map (2-D label image).")
    parser.add_argument("-d", "--detections", required=True, help="Detections table with one row per point.")
    parser.add_argument("--x_column", required=True, help="X coordinate column of the detections table (1-based column number or column name).")
    parser.add_argument("--y_column", required=True, help="Y coordinate column of the detections table (1-based column number or column name).")
    parser.add_argument("--no_header", action="store_true", help="The detections table has no header line.")
    parser.add_argument("-c", "--category_column", help="Category column of the detections table (e.g. gene names), used for the count matrix.")
    parser.add_argument("--counts", action="store_true", help="Produce a count matrix (detections per label and category). Requires --category_column.")
    parser.add_argument("--output", required=True, help="Output table (detections with the assigned label appended).")
    parser.add_argument("--output_counts", help="Output path of the count matrix (requires --counts).")
    parser.add_argument("--version", action="version", version="0.1.0")
    args = parser.parse_args()

    if args.counts and not args.category_column:
        parser.error("--counts requires --category_column")
    if args.output_counts and not args.counts:
        parser.error("--output_counts requires --counts")

    # Read the label map and normalize its axes to YX (honoring axis metadata)
    label_image = giatools.Image.read(args.label_map, normalize_axes='YX')
    label_image = np.asarray(label_image.data)

    # Read the detections table, preserving the original columns and order
    detections = pd.read_csv(args.detections, sep=None, engine="python", header=0 if not args.no_header else None)

    x_column = resolve_column(detections, args.x_column, "X coordinate")
    y_column = resolve_column(detections, args.y_column, "Y coordinate")
    labels = lookup_labels(label_image, detections[x_column], detections[y_column])

    # Append the label column; with a header the column is named "label",
    # without a header the column is appended without a header entry
    if not args.no_header and "label" in detections.columns:
        raise ValueError("The detections table already contains a 'label' column")
    result = detections.copy()
    result["label"] = labels
    result.to_csv(args.output, sep="\t", index=False, header=not args.no_header)

    # Optionally write the count matrix: rows = labels, columns = categories
    if args.counts:
        category_column = resolve_column(detections, args.category_column, "category")
        categories = detections[category_column].fillna("NA").astype(str)
        counts = pd.crosstab(labels, categories)
        counts.index.name = "label"
        counts.to_csv(args.output_counts, sep="\t")
