"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the tile-size estimation step of the iss-nf in-situ-sequencing
pipeline (https://github.com/BioImageTools/iss-nf, MIT license).

"""

import argparse
import base64
import math
import os

import numpy as np
import matplotlib
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_tile_grid(image, tile_size, output_html):
    vmax = np.percentile(image, 98)
    plt.figure(figsize=(10, 10))
    plt.imshow(image, cmap='gray', vmax=vmax)
    height, width = image.shape[:2]

    for i in range(0, width, tile_size):
        plt.axvline(i, color='red', linewidth=0.5)

    for j in range(0, height, tile_size):
        plt.axhline(j, color='red', linewidth=0.5)

    plt.ylim(height, 0)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title(f'Picked tile size: {tile_size} px')
    plt.tight_layout()
    plot_path = os.path.splitext(output_html)[0] + '.png'
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

    with open(plot_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

    html_content = f"""
    <html>
    <head><title>Tile size QC</title></head>
    <body>
    <h1>Tile size QC</h1>
    <p>This plot shows the picked tile size ({tile_size} px) for the image.</p>
    <img src="data:image/png;base64,{encoded_string}" alt="Tile size QC plot">
    </body>
    </html>
    """
    with open(output_html, 'w') as f:
        f.write(html_content)
    os.remove(plot_path)


def write_fov_name(fov):
    return f"fov_{fov:03d}"


def estimate_tile_size(image_path, output_tile_size, output_fovs, output_html):
    image = tifffile.memmap(image_path)
    image_shape = image.shape

    if min(image_shape) > 10000:
        max_size = 3000
        target_size = 2000
        l1 = 1100
        l2 = 3000
        max_size = min(image_shape[0], image_shape[1], max_size)
        margin_size = {t: (image_shape[0] % t, image_shape[1] % t) for t in range(100, max_size, 100)}
    else:
        max_size = int(min(image_shape) / 2)
        target_size = int(min(image_shape) / 4)
        l1 = int(min(image_shape) / 10)
        l2 = int(min(image_shape) / 2)
        max_size = min(image_shape[0], image_shape[1], max_size)
        margin_size = {t: (image_shape[0] % t, image_shape[1] % t) for t in range(10, max_size, 10)}

    pairs = []
    for size, (remainder_rows, remainder_cols) in margin_size.items():
        if l1 < remainder_rows < l2 and l1 < remainder_cols < l2:
            pairs.append([size, [remainder_rows, remainder_cols]])

    # Pick the tile size whose remainders are most balanced (i.e., the tiling
    # leaves the most equally sized partial tiles at the image edges)
    min_difference = float('inf')
    for pair in pairs:
        difference = abs(pair[1][0] - pair[1][1])
        if difference < min_difference:
            min_difference = difference

    candidates = [pair for pair in pairs if abs(pair[1][0] - pair[1][1]) == min_difference]
    selected_tile_size = min(candidates, key=lambda x: abs(x[0] - target_size))[0]

    plot_tile_grid(image, selected_tile_size, output_html)

    with open(output_tile_size, 'w') as fh:
        fh.write(str(selected_tile_size))

    horizontal_tiles = math.ceil(image_shape[0] / selected_tile_size)
    vertical_tiles = math.ceil(image_shape[1] / selected_tile_size)
    total_fovs = horizontal_tiles * vertical_tiles

    with open(output_fovs, "w") as fh:
        for fov in range(total_fovs):
            fh.write(write_fov_name(fov) + '\n')

    return selected_tile_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate the tile size for tiling a large image")
    parser.add_argument("input_image", help="Path to the (anchor) image from which to estimate the tile size")
    parser.add_argument("output_tile_size", help="Path to the output file containing the picked tile size")
    parser.add_argument("output_fovs", help="Path to the output file containing the names of all fields of view (tiles)")
    parser.add_argument("output_html", help="Path to the HTML QC report showing the picked tile grid")
    args = parser.parse_args()

    estimate_tile_size(args.input_image, args.output_tile_size, args.output_fovs, args.output_html)
