"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

"""

import argparse

import pandas as pd


def concatenate_tables(input_files, output_file):
    # Inputs may arrive as a single comma-separated token (Galaxy renders
    # multiple="true" data parameters comma-joined) or as separate tokens
    input_files = [path for token in input_files for path in token.split(',')]
    tables = []
    for input_file in input_files:
        tables.append(pd.read_csv(input_file))
    concatenated = pd.concat(tables, ignore_index=True)
    concatenated.to_csv(output_file, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concatenate tabular files (single header row)")
    parser.add_argument("output", help="Path to the concatenated output file")
    parser.add_argument("inputs", nargs="+", help="Paths to the input files to concatenate")
    args = parser.parse_args()

    concatenate_tables(args.inputs, args.output)
