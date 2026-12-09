import argparse
import math
import os.path
import random
import warnings

import giatools.io
import numpy as np
import skimage.feature
import skimage.io
import skimage.util


def slice_image(input_file, out_folder, window_size=64, stride=1, bg_thresh=1, limit_slices=False, n_thresh=5000, seed=None, pad=False, coordinates=None):

    # Primarily for testing purposes
    if seed is not None:
        random.seed(seed)

    img_raw = giatools.io.imread(input_file)
    if len(img_raw.shape) == 2:
        # grayscale image: append a channel axis (images are processed
        # channel-last)
        img_raw = np.expand_dims(img_raw, 2)

    if pad:
        # Exhaustive tiling: emit a window at every grid position, including
        # partial windows at the right/bottom image edges, which are zero-padded
        # to the full window size. The window index is the row-major grid index.
        n_rows = math.ceil(img_raw.shape[0] / stride)
        n_cols = math.ceil(img_raw.shape[1] / stride)
        total = n_rows * n_cols

        def windows():
            for index in range(total):
                y, x = (index // n_cols) * stride, (index % n_cols) * stride
                patch = img_raw[y:y + window_size, x:x + window_size]
                pad_y = max(0, window_size - patch.shape[0])
                pad_x = max(0, window_size - patch.shape[1])
                if pad_y > 0 or pad_x > 0:
                    patch = np.pad(patch, ((0, pad_y), (0, pad_x), (0, 0)), mode='constant')
                yield index, y, x, patch
    else:
        # Original behaviour: only full windows are generated (partial edge
        # windows are omitted). The window index is the row-major index of the
        # sliding-window view.
        with warnings.catch_warnings():  # ignore FutureWarning
            warnings.simplefilter("ignore")
            patches_raw = skimage.util.view_as_windows(img_raw, (window_size, window_size, img_raw.shape[2]), step=stride)
            n_cols = patches_raw.shape[1]
            patches_raw = patches_raw.reshape([-1, window_size, window_size, img_raw.shape[2]])
        total = patches_raw.shape[0]

        def windows():
            for index, patch in enumerate(patches_raw):
                y, x = (index // n_cols) * stride, (index % n_cols) * stride
                yield index, y, x, patch

    # samples for thresholding the amount of slices
    if limit_slices and n_thresh > 0:
        sample = random.sample(range(total), n_thresh)
    else:
        sample = []

    coordinates_rows = []
    for index, y, x, patch in windows():
        # TODO improve
        sum_image = np.sum(patch, 2) / img_raw.shape[2]

        if bg_thresh > 0:
            sum_image = skimage.util.img_as_uint(sum_image)
            g = skimage.feature.greycomatrix(sum_image, [1, 2], [0, np.pi / 2], nnormed=True, symmetric=True)
            hom = np.var(skimage.feature.greycoprops(g, prop='homogeneity'))
            if hom > bg_thresh:
                continue

        if limit_slices:
            if index not in sample:
                continue

        res = skimage.util.img_as_uint(patch)  # Attention: precision loss
        if res.ndim == 3 and res.shape[2] == 1:
            # single-channel patches are saved as 2D images
            res = res[:, :, 0]
        skimage.io.imsave(os.path.join(out_folder, "%d.tiff" % index), res, plugin='tifffile')

        # ROI of the window in the original image (before any padding)
        coordinates_rows.append((
            index,
            y,
            x,
            min(y + window_size, img_raw.shape[0]),
            min(x + window_size, img_raw.shape[1]),
        ))

    if coordinates is not None:
        with open(coordinates, 'w') as fh:
            fh.write('tile_id\ty_min\tx_min\ty_max\tx_max\n')
            for row in coordinates_rows:
                fh.write('\t'.join(str(value) for value in row) + '\n')


def _int_or_none(value):
    return int(value) if value not in (None, '') else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', type=argparse.FileType('r'), help='Input file')
    parser.add_argument('out_folder', help='Output directory')
    parser.add_argument('--stride', dest='stride', type=int, default=1, help='Applied stride')
    parser.add_argument('--window_size', dest='window_size', type=int, default=64, help='Size of resulting patches')
    parser.add_argument('--bg_thresh', dest='bg_thresh', type=float, default=0, help='Skip background patches without information using a treshold')
    parser.add_argument('--n_thresh', dest='n_thresh', type=int, default=0, help='Maximum number of slices to retain')
    parser.add_argument('--seed', dest='seed', type=_int_or_none, default=None, help='Seed for random choice of slices')
    parser.add_argument('--pad', dest='pad', action='store_true', default=False, help='Include partial edge windows, zero-padded to the full window size (exhaustive tiling)')
    parser.add_argument('--coordinates', dest='coordinates', type=str, default=None, help='Write the ROI of each patch (in the original image) to this TSV file')
    parser.add_argument('--tile_size_table', dest='tile_size_table', type=str, default=None, help='Read the patch size from this table (overrides --window_size); the file content is expected to be a single integer')
    args = parser.parse_args()

    if args.tile_size_table is not None:
        with open(args.tile_size_table) as fh:
            args.window_size = int(fh.read().strip().split()[0])
        # exhaustive tiling: non-overlapping tiles
        args.stride = args.window_size

    slice_image(
        args.input_file.name,
        args.out_folder,
        stride=args.stride,
        window_size=args.window_size,
        bg_thresh=args.bg_thresh,
        limit_slices=args.n_thresh > 0,
        n_thresh=args.n_thresh,
        seed=args.seed,
        pad=args.pad,
        coordinates=args.coordinates,
    )
