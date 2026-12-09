"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the threshold-selection step of the iss-nf in-situ-sequencing
pipeline (https://github.com/BioImageTools/iss-nf, MIT license).

Selects the spot-detection threshold based on the false discovery rate
estimated via the empty barcodes in the codebook.

"""

import argparse
import base64
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def get_ratio(empties, total):
    return empties / total


def find_special_element1(pairs):
    """Median of the thresholds whose FDR ratio is acceptable."""
    pairs.sort(key=lambda x: x[0], reverse=True)
    first_elements = [pair[0] for pair in pairs]
    return np.median(first_elements)


def find_special_element2(elements):
    """Pick the highest threshold among the top-5 by decoded/detected ratio."""
    sorted_by_second = sorted(elements, key=lambda x: (-x[2], x[1], -x[0]))
    filtered_data = []
    zero_encountered = False

    for obj in sorted_by_second:
        if obj[1] == 0.0:
            if not zero_encountered:
                filtered_data.append(obj)
                zero_encountered = True
        else:
            filtered_data.append(obj)

    top_5_lowest_second = filtered_data[:5]
    sorted_top_5_by_third = sorted(top_5_lowest_second, key=lambda x: x[2], reverse=True)
    return max(obj[0] for obj in sorted_top_5_by_third)


def select_best_threshold(thresholds, ratios, expected_accuracy, gene_panel_on_empty_barcode_ratio, decoded_spots, detected_spots):
    picked_threshold1 = []
    picked_threshold2 = []

    for ratio, threshold, decode, detect in zip(ratios, thresholds, decoded_spots, detected_spots):
        if expected_accuracy is not None and ratio < expected_accuracy / gene_panel_on_empty_barcode_ratio:
            picked_threshold1.append([threshold, ratio])
        picked_threshold2.append([threshold, ratio, decode / detect])
    if picked_threshold1:
        return find_special_element1(picked_threshold1)
    return find_special_element2(picked_threshold2)


def plot_report(results, picked_threshold, gene_panel_on_empty_barcode_ratio, output_html):
    plt.figure(figsize=(10, 8))

    for _, row in results.iterrows():
        fov = row['fov']
        thresholds = row['threshold']
        ratios = [r * gene_panel_on_empty_barcode_ratio for r in row['ratio']]
        decoded_spots = row['#Decoded']
        plt.scatter(thresholds, ratios, c=decoded_spots, cmap='viridis', s=np.array(decoded_spots) * 0.01)
        for threshold, ratio, spots in zip(thresholds, ratios, decoded_spots):
            plt.text(threshold, ratio, fov, fontsize=9, ha='right', va='bottom')

    plt.colorbar(label='Number of Decoded')

    plt.title('Scatter Plot of Thresholds vs. FDRs Colored by Number of Decoded')
    plt.xlabel('Thresholds')
    plt.ylabel('FDRs')
    plt.xscale('log')
    plt.axvline(x=picked_threshold, color='r', ls='--', label=f'Picked threshold - {picked_threshold}')
    plt.legend()
    plot_path = os.path.splitext(output_html)[0] + '.png'
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

    with open(plot_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

    html_content = f"""
    <html>
    <head><title>Threshold QC</title></head>
    <body>
    <h1>Threshold QC</h1>
    <p>This plot shows how the threshold is chosen based on the number of decoded vs. FDR for all chosen tiles. Picked threshold: {picked_threshold}.</p>
    <img src="data:image/png;base64,{encoded_string}" alt="Threshold QC plot">
    </body>
    </html>
    """
    with open(output_html, 'w') as f:
        f.write(html_content)
    os.remove(plot_path)


def auto_threshold(metadata_path, decoded_tables, output_threshold, output_html, output_table):
    # Inputs may arrive as a single comma-separated token (Galaxy renders
    # multiple="true" data parameters comma-joined) or as separate tokens
    decoded_tables = [path for token in decoded_tables for path in token.split(',')]
    with open(metadata_path) as fh:
        metadata = json.load(fh)
    empty_barcodes = metadata['empty_barcodes']
    expected_accuracy = metadata.get('expected_accuracy')
    remove_genes = metadata.get('remove_genes', [])
    invalid_codes = metadata['invalid_codes']
    n_genes_panel = metadata['total_number_genes']

    empty_n = len(empty_barcodes)
    panel_n = n_genes_panel - len(remove_genes) + empty_n
    gene_panel_on_empty_barcode_ratio = panel_n / empty_n

    rows = []
    for path in decoded_tables:
        filename = os.path.basename(path)
        fov_name = filename.split('-')[0]
        last_part = filename.split('-')[-1]
        threshold = float(os.path.splitext(last_part)[0])
        df = pd.read_csv(path, sep=None, engine='python')  # sniff , or tab

        filtered_df = df[df['passes_thresholds'] == True]  # noqa: E712
        filtered_df = filtered_df[~filtered_df['target'].isin(empty_barcodes)]
        filtered_df = filtered_df[~filtered_df['target'].isin(remove_genes)]
        filtered_df = filtered_df[~filtered_df['target'].isin(invalid_codes)]
        empty_barcodes_count = df[df['target'].isin(empty_barcodes)].shape[0]

        rows.append({
            '#Detected': len(df),
            'fov': fov_name,
            'threshold': threshold,
            '#Decoded': len(filtered_df),
            'ratio': get_ratio(empty_barcodes_count, len(df)),
        })
    df_general = pd.DataFrame(rows, columns=['fov', 'threshold', 'ratio', '#Decoded', '#Detected'])
    df_general.to_csv(output_table, index=False)

    results = df_general.groupby('fov').agg({
        'threshold': lambda x: x.tolist(),
        'ratio': lambda x: x.tolist(),
        '#Decoded': lambda x: x.tolist(),
        '#Detected': lambda x: x.tolist(),
    }).reset_index()

    scores = []
    for _, row in results.iterrows():
        scores.append(select_best_threshold(
            row['threshold'], row['ratio'], expected_accuracy,
            gene_panel_on_empty_barcode_ratio, row['#Decoded'], row['#Detected']))
    picked_threshold = float(np.max(scores))

    plot_report(results, picked_threshold, gene_panel_on_empty_barcode_ratio, output_html)

    with open(output_threshold, 'w') as fh:
        fh.write(str(picked_threshold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pick the spot-detection threshold based on the false discovery rate")
    parser.add_argument("metadata", help="Path to the experiment metadata (JSON)")
    parser.add_argument("decoded_tables", nargs="+", help="Path(s) to the decoded spot table(s) ({fov}-starfish_results-{threshold}.csv)")
    parser.add_argument("output_threshold", help="Path to the output file containing the picked threshold")
    parser.add_argument("output_html", help="Path to the HTML QC report")
    parser.add_argument("output_table", help="Path to the output table with the FDR statistics")
    args = parser.parse_args()

    auto_threshold(args.metadata, args.decoded_tables, args.output_threshold, args.output_html, args.output_table)
