"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the PoSTcode probabilistic decoding step of the iss-nf
in-situ-sequencing pipeline (https://github.com/BioImageTools/iss-nf, MIT
license), using the decoding core of PoSTcode
(https://github.com/gerstung-lab/postcode, MIT license, (c) 2021 Milana
Gataric), vendored in postcode_decoding_functions.py.

"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postcode_decoding_functions as post_decfunc  # noqa: E402

POSTCODE_FAILURE_MESSAGE = (
    'PoSTcode failed: Negative eigenvalues affect the covariance matrix '
    'utilized in multivariate normal distribution, requiring it to be '
    'positive definite when employed by the PostCode.')


def read_table(path):
    """Read a comma- or tab-separated table (Galaxy converts CSV inputs to tabular)."""
    with open(path) as fh:
        first_line = fh.readline()
    delimiter = '\t' if '\t' in first_line else ','
    return pd.read_csv(path, sep=delimiter)


def concat_spot_traces(traces_dir):
    """Concatenate the per-field-of-view spot traces (npy) into the PoSTcode input.

    Traces have shape (n_spots, n_rounds, n_channels) and are swapped to
    (n_spots, n_channels, n_rounds), as expected by PoSTcode.
    """
    npy_files = sorted(
        os.path.join(traces_dir, name) for name in os.listdir(traces_dir)
        if name.endswith('.npy'))
    traces = [np.swapaxes(np.load(npy_file), 1, 2) for npy_file in npy_files]
    return np.concatenate(traces, axis=0)


def concat_decoded_tables(tables_dir):
    """Concatenate the per-field-of-view decoded spot tables (single header row)."""
    table_files = sorted(
        os.path.join(tables_dir, name) for name in os.listdir(tables_dir)
        if name.endswith(('.csv', '.tsv', '.tabular')))
    tables = [read_table(table_file) for table_file in table_files]
    return pd.concat(tables, ignore_index=True)


def load_codebook(codebook_json):
    """Parse a SpaceTx codebook (JSON) into target names and binary barcodes.

    Returns (targets, barcodes_01) where barcodes_01 has shape
    (n_barcodes, n_channels, n_rounds) and barcodes_01[k, c, r] is the
    codeword value of target k at channel c and round r (the same dense
    representation that starfish's Codebook produces after swapping the
    round/channel axes).
    """
    with open(codebook_json) as fh:
        codebook = json.load(fh)
    targets = []
    entries = []
    max_round = -1
    max_channel = -1
    for mapping in codebook['mappings']:
        targets.append(mapping['target'])
        for entry in mapping['codeword']:
            entries.append((len(targets) - 1, int(entry['c']), int(entry['r']), float(entry['v'])))
            max_round = max(max_round, int(entry['r']))
            max_channel = max(max_channel, int(entry['c']))
    barcodes_01 = np.zeros((len(targets), max_channel + 1, max_round + 1))
    for k, c, r, v in entries:
        barcodes_01[k, c, r] = v
    return np.array(targets), barcodes_01


def postcode_decode(metadata_path, codebook_json, starfish_table, spots, prob_threshold, output_csv):
    with open(metadata_path) as fh:
        metadata = json.load(fh)
    empty_barcodes = metadata['empty_barcodes']
    remove_genes = metadata.get('remove_genes', [])
    invalid_codes = metadata['invalid_codes']

    targets, barcodes_01 = load_codebook(codebook_json)

    try:
        out = post_decfunc.decoding_function(spots, barcodes_01, print_training_progress=False)
        df_class_names = np.concatenate((targets, ['infeasible', 'background', 'nan']))

        postcode_decoded_df = post_decfunc.decoding_output_to_dataframe(
            out, df_class_names, df_class_names)

        spot_table = pd.DataFrame()
        spot_table['target_postcode'] = postcode_decoded_df.Name.values
        spot_table['postcode_probability'] = postcode_decoded_df.Probability.values
        spot_table['passes_thresholds_postcode'] = True
        spot_table.loc[
            spot_table['target_postcode'].isin(invalid_codes),
            'passes_thresholds_postcode'] = False
        spot_table.loc[
            spot_table['target_postcode'].isin(remove_genes),
            'passes_thresholds_postcode'] = False
        spot_table.loc[
            spot_table['target_postcode'].isna(),
            'passes_thresholds_postcode'] = False
        spot_table.loc[
            spot_table['postcode_probability'] <= prob_threshold,
            'passes_thresholds_postcode'] = False

        if empty_barcodes is not None:
            spot_table['decoded_spots'] = spot_table['passes_thresholds_postcode']
            spot_table.loc[
                spot_table['target_postcode'].isin(empty_barcodes),
                'decoded_spots'] = False
        else:
            spot_table['decoded_spots'] = spot_table['passes_thresholds_postcode']

        starfish_table['Probability'] = spot_table['postcode_probability'].values
        starfish_table['target_postcode'] = spot_table['target_postcode'].values
        starfish_table['passes_thresholds_postcode'] = spot_table['passes_thresholds_postcode'].values
        starfish_table['decoded_spots'] = spot_table['decoded_spots'].values
        starfish_table.to_csv(output_csv, index=False)

    except Exception:
        with open(output_csv, 'w+') as fh:
            fh.writelines(POSTCODE_FAILURE_MESSAGE)


def main():
    parser = argparse.ArgumentParser(
        description="Probabilistically re-decode spots with PoSTcode")
    parser.add_argument("traces_dir", help="Directory containing the spot traces (npy) per field of view")
    parser.add_argument("tables_dir", help="Directory containing the decoded spot tables (CSV) per field of view")
    parser.add_argument("codebook", help="Path to the SpaceTx codebook (JSON)")
    parser.add_argument("metadata", help="Path to the experiment metadata (JSON)")
    parser.add_argument("output", help="Path to the decoded output table (CSV)")
    parser.add_argument("--prob_threshold", type=float, default=0.7,
                        help="Spots with a posterior probability below this threshold are not decoded")
    args = parser.parse_args()

    spots = concat_spot_traces(args.traces_dir)
    starfish_table = concat_decoded_tables(args.tables_dir)
    postcode_decode(args.metadata, args.codebook, starfish_table, spots, args.prob_threshold, args.output)


if __name__ == "__main__":
    main()
