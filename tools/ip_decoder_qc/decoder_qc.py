"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the decoding-QC step of the iss-nf in-situ-sequencing pipeline
(https://github.com/BioImageTools/iss-nf, MIT license).

Creates an HTML QC report for the decoded spots of an ISS experiment:
summary statistics (#Detected, #Decoded, Percent, FDR%), spatial scatter
plots of the decoded spots, per-gene spot counts (with empty barcodes and
housekeepers highlighted, and an estimate of the limit of blank), and the
top/bottom genes by spot count. Starfish and PoSTcode decoding results
(when present in the table) are reported side by side.

"""

import argparse
import base64
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color']


def get_fdr(empties, total, n_genes_panel, empty_barcodes, remove_genes):
    empty_n = len(empty_barcodes)
    if remove_genes is not None:
        panel_n = n_genes_panel - len(remove_genes) + empty_n
    else:
        panel_n = n_genes_panel + empty_n
    if total == 0:
        return 0.0
    return (empties / total) * (panel_n / empty_n)


def get_lob(blanks):
    return np.mean(blanks) + (1.645 * np.std(blanks))


def summary_row(df, target_col, passes_col, empty_barcodes, remove_genes, invalid_codes, n_gene_panel):
    filtered_df = df[df[passes_col] == True]  # noqa: E712
    filtered_df = filtered_df[~filtered_df[target_col].isin(empty_barcodes)]
    filtered_df = filtered_df[~filtered_df[target_col].isin(remove_genes)]
    filtered_df = filtered_df[~filtered_df[target_col].isin(invalid_codes)]

    total_s = df[df[passes_col]]
    empty_barcodes_count = df[df[passes_col] & df[target_col].isin(empty_barcodes)]

    return {
        '#Detected': len(df),
        '#Decoded': len(filtered_df),
        'Percent': len(filtered_df) / len(df) * 100 if len(df) else 0.0,
        'FDR%': get_fdr(empty_barcodes_count.shape[0], total_s.shape[0],
                        n_gene_panel, empty_barcodes, remove_genes) * 100,
    }


def add_scale_bar(ax, microm_per_px, length_px=100):
    """Draw a simple scale bar (replacement for matplotlib-scalebar)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    bar_x0 = x0 + 0.05 * (x1 - x0)
    bar_y = y0 + 0.05 * (y1 - y0)
    ax.plot([bar_x0, bar_x0 + length_px], [bar_y, bar_y], color='k', linewidth=2)
    ax.text(bar_x0 + length_px / 2, bar_y + 0.01 * (y1 - y0),
            f'{length_px * microm_per_px:g} µm', ha='center', va='bottom', fontsize=8)


def scatter_plot(ax, data, gene_cm, x_col='xc', y_col='yc', microm_per_px=None,
                 plot_title='', point_size=2, alpha=1, others_color='lightgrey'):
    ax.scatter(data[x_col], data[y_col], s=point_size, alpha=alpha,
               color=others_color, label='Others')
    for gene in gene_cm:
        gene_data = data.loc[gene]
        ax.scatter(gene_data[x_col], gene_data[y_col], s=point_size, alpha=alpha,
                   color=gene_cm[gene], label=gene)
    lgnd = ax.legend(loc='upper right', ncol=1)
    for handle in lgnd.legend_handles:
        handle.set_sizes([50])
    if microm_per_px is not None:
        add_scale_bar(ax, microm_per_px)
    plt.title(plot_title)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('none')
    ax.xaxis.set_ticks([])
    ax.yaxis.set_ticks([])
    ax.set_facecolor('white')


def convert_palette_to_plotly(cmap):
    return [f'rgb({int(r[0]*255)},{int(r[1]*255)},{int(r[2]*255)})' for r in cmap(range(256))]


def gene_count_bar(gene_counts, title, x_title, y_title, colors=None):
    fig = go.Figure(go.Bar(
        x=list(gene_counts.index),
        y=list(np.asarray(gene_counts.values).flatten()),
        marker_color=colors,
        text=[f'Total: {count}' for count in np.asarray(gene_counts.values).flatten()],
        hoverinfo='text',
    ))
    fig.update_layout(
        title=title,
        xaxis=dict(title=x_title),
        yaxis=dict(title=y_title),
        xaxis_tickangle=-45,
        height=400,
        width=600,
    )
    return fig


def plot_method_qc(df, target_col, passes_col, method_label, empty_barcodes, remove_genes,
                   invalid_codes, desired_genes, housekeepers, microm_per_px, png_paths):
    """Create the per-method QC plots; returns the plotly figures to embed."""
    filtered_spots = df[df[passes_col]].set_index(target_col)
    gene_counts = filtered_spots.groupby(filtered_spots.index).count()['xc'].sort_values(ascending=False)

    # spatial scatter of the decoded spots
    if desired_genes:
        gene_count_subset_top = desired_genes
    else:
        gene_count_subset_top = gene_counts.iloc[:5].index.tolist()
    gene_colors = {gene: COLORS[i % len(COLORS)] for i, gene in enumerate(gene_count_subset_top)}

    spots_for_scatter = df[df[passes_col] &
                           ~df[target_col].isin(remove_genes)].set_index(target_col)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter_plot(ax, spots_for_scatter, gene_cm=gene_colors, x_col='xc', y_col='yc',
                 microm_per_px=microm_per_px, plot_title=f'Gene Expression decoded by {method_label}',
                 point_size=0.5, alpha=0.4, others_color='k')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.gca().invert_yaxis()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.gca().set_aspect('equal')
    plt.tight_layout()
    png_path = f'GeneExpression-DecodedBy{method_label}.png'
    png_paths.append(png_path)
    plt.savefig(png_path)
    plt.close()

    # per-target counts with empty barcodes, housekeepers and LoB
    df2 = filtered_spots.groupby(filtered_spots.index).count().sort_values('xc', ascending=False)
    df2['i'] = range(df2.shape[0])
    if not housekeepers:
        housekeepers = [gene_counts.index[1], gene_counts.index[-1]] if len(gene_counts) > 1 \
            else gene_counts.index.tolist()
    empty_barcode_counts = df2[df2.index.isin(empty_barcodes)]
    lob = get_lob(empty_barcode_counts.iloc[:, 0]) if len(empty_barcode_counts) else float('nan')
    housekeeper_counts = df2[df2.index.isin(housekeepers)]
    regular_target_counts = df2[~df2.index.isin(housekeepers)]
    regular_target_counts = regular_target_counts[~regular_target_counts.index.isin(empty_barcodes)]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(regular_target_counts['i'], regular_target_counts['xc'],
               s=12, facecolor='k', label='Targets')
    ax.scatter(empty_barcode_counts['i'], empty_barcode_counts['xc'],
               s=36, facecolor='r', label='Empty barcodes')
    ax.scatter(housekeeper_counts['i'], housekeeper_counts['xc'],
               s=36, facecolor='lightgreen', label='Housekeepers')
    if np.isnan(lob):
        lob = 0
    plt.axhline(y=lob, color='r', linestyle='--', linewidth=0.5, label=f'LoB: {round(lob)} spots')
    ax.set_yscale('log')
    ax.set_title(f'{method_label} results', fontsize=14)
    ax.set_ylabel('Spot counts', fontsize=14)
    ax.set_xlabel('Target panel', fontsize=14)
    ax.legend()
    plt.tight_layout()
    png_path = f'{method_label}_Result.png'
    png_paths.append(png_path)
    plt.savefig(png_path)
    plt.close()

    # empty barcode counts
    df3 = empty_barcode_counts.iloc[:, 0:1].rename(
        columns={empty_barcode_counts.columns[0]: 'Spot count'})
    fig_empty_barcodes = go.Figure(go.Bar(
        y=list(df3.index),
        x=list(df3['Spot count']),
        orientation='h',
        marker_color='#FF7F50',
    ))
    fig_empty_barcodes.update_layout(
        title=f'Spot counts for Empty Barcodes in {method_label}',
        xaxis=dict(title='Spot count'),
        yaxis=dict(title='Empty barcodes'),
        height=400,
        width=600,
    )

    if not housekeepers:
        housekeepers = gene_counts.iloc[:2].index.tolist()
    gene_counts_subset = gene_counts[gene_counts.index.isin(housekeepers)]
    fig_gene_counts = gene_count_bar(
        gene_counts_subset, f'Gene Spot Counts in {method_label}', 'Genes', 'Spot Counts',
        colors=[COLORS[i % len(COLORS)] for i in range(len(gene_counts_subset))])
    fig_top_genes = gene_count_bar(
        gene_counts.iloc[:26], f'Top 25 Genes by % Total Spots in {method_label}',
        'Genes', '% Total Spots', colors=convert_palette_to_plotly(plt.get_cmap('coolwarm')))
    fig_bottom_genes = gene_count_bar(
        gene_counts.iloc[-25:], f'Bottom 25 Genes by % Total Spots in {method_label}',
        'Genes', '% Total Spots', colors=convert_palette_to_plotly(plt.get_cmap('coolwarm')))

    figures = [
        ('Gene Spot Counts in ' + method_label, fig_gene_counts),
        ('Top 25 Genes by % Total Spots in ' + method_label, fig_top_genes),
        ('Bottom 25 Genes by % Total Spots in ' + method_label, fig_bottom_genes),
        ('Spot counts for Empty Barcodes in ' + method_label, fig_empty_barcodes),
    ]

    # for PoSTcode: counts of the non-decoded spots
    if passes_col.endswith('_postcode'):
        non_decoded_spots = df.loc[~df[passes_col], target_col].value_counts(dropna=False)
        fig_non_decoded = go.Figure(go.Bar(
            x=[str(i) for i in non_decoded_spots.index],
            y=list(non_decoded_spots.values),
            marker=dict(color=list(non_decoded_spots.values), colorscale='Viridis'),
        ))
        fig_non_decoded.update_layout(
            title='Non-decoded spot counts in PoSTcode',
            xaxis=dict(title='Spot'),
            yaxis=dict(title='Count'),
            height=400,
            width=600,
        )
        figures.insert(0, ('Non-decoded PoSTcode spot counts', fig_non_decoded))

    return figures


def create_qc(table_path, metadata_path, output_html):
    with open(metadata_path) as fh:
        metadata = json.load(fh)
    empty_barcodes = metadata['empty_barcodes']
    remove_genes = metadata.get('remove_genes', [])
    invalid_codes = metadata['invalid_codes']
    desired_genes = metadata.get('desired_genes') or []
    housekeepers = metadata.get('housekeepers') or []
    n_gene_panel = metadata['total_number_genes']
    microm_per_px = metadata['MICROM_PER_PX']

    with open(table_path) as fh:
        first_line = fh.readline()

    html_content = '<html><head><title>Interactive Decoding Plots</title></head><body>'

    if first_line.startswith('PoSTcode failed'):
        html_content += '<h1>Decoding by PoSTcode failed</h1>'
        html_content += first_line.strip()
        html_content += '</body></html>'
        with open(output_html, 'w') as f:
            f.write(html_content)
        return

    df = pd.read_csv(table_path)

    methods = [('starfish', 'target', 'passes_thresholds')]
    if 'target_postcode' in df.columns:
        methods.append(('postcode', 'target_postcode', 'passes_thresholds_postcode'))

    png_paths = []
    summary_tables = {}
    method_figures = []
    for method_label, target_col, passes_col in methods:
        summary_tables[method_label] = pd.DataFrame([summary_row(
            df, target_col, passes_col, empty_barcodes, remove_genes,
            invalid_codes, n_gene_panel)])
        method_figures.append((method_label, plot_method_qc(
            df, target_col, passes_col, 'PoSTcode' if method_label == 'postcode' else 'Starfish',
            empty_barcodes, remove_genes, invalid_codes, desired_genes, housekeepers,
            microm_per_px, png_paths)))

    for method_label, figures in method_figures:
        if method_label == 'postcode':
            html_content += '<h1>Summary of the PoSTcode decoding</h1>'
        else:
            html_content += '<h1>Summary of the starfish decoding</h1>'
        html_content += summary_tables[method_label].to_html(index=False)
        for title, fig in figures:
            html_content += f'<h1>{title}</h1>'
            html_content += fig.to_html(full_html=False, include_plotlyjs='cdn')

    for plot_name in png_paths:
        html_content += f'<h1>{os.path.splitext(plot_name)[0]}</h1>'
        with open(plot_name, 'rb') as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            html_content += f'<div class="plot-container"><img src="data:image/png;base64,{img_base64}"></div>'
        os.remove(plot_name)
    html_content += '</body></html>'

    with open(output_html, 'w') as f:
        f.write(html_content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create an HTML QC report for decoded ISS spots")
    parser.add_argument("decoded_table", help="Path to the decoded spot table (CSV)")
    parser.add_argument("metadata", help="Path to the experiment metadata (JSON)")
    parser.add_argument("output_html", help="Path to the HTML QC report")
    args = parser.parse_args()

    create_qc(args.decoded_table, args.metadata, args.output_html)
