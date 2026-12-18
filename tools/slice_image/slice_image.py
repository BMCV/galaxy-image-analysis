import argparse
import os.path
import random
import warnings

import giatools.io
import numpy as np
import pandas as pd
import skimage.feature
import skimage.io
import skimage.util


def slice_image(
    input_file,
    out_folder,
    window_size=64,
    window_size_y=None,
    stride=1,
    bg_thresh=1,
    fg_fraction=0,
    limit_slices=False,
    n_thresh=5000,
    seed=None,
    h5_path=None,
    summary_path=None,
    replay_summary=None,
):

    # Primarily for testing purposes
    if seed is not None:
        random.seed(seed)

    img_raw = giatools.io.imread(input_file)
    if img_raw.ndim == 2:
        img_raw = np.expand_dims(img_raw, 2)  # (Y, X) -> (Y, X, 1)

    # Replay a crop summary: extract exactly the patches listed in the summary,
    # in the recorded order. All tiling/filtering parameters are ignored.
    if replay_summary is not None:
        summary = pd.read_csv(replay_summary, sep='\t')
        if h5_path is not None and (summary['height'].nunique() > 1 or summary['width'].nunique() > 1):
            raise ValueError('The crop summary contains patches of different sizes; the HDF5 output requires uniform patch sizes')
        kept = list()
        for _, row in summary.iterrows():
            y0, x0 = int(row['y0']), int(row['x0'])
            ph, pw = int(row['height']), int(row['width'])
            if y0 < 0 or x0 < 0 or y0 + ph > img_raw.shape[0] or x0 + pw > img_raw.shape[1]:
                raise ValueError(f'Patch at ({y0}, {x0}) with size {ph}x{pw} is outside the input image')
            patch = skimage.util.img_as_uint(img_raw[y0:y0 + ph, x0:x0 + pw, :])  # Attention: precision loss
            skimage.io.imsave(os.path.join(out_folder, f"{int(row['index'])}.tiff"), patch, plugin='tifffile')
            kept.append(patch)
        _write_h5(h5_path, kept, shape_hint=(int(summary['height'].iloc[0]), int(summary['width'].iloc[0]), img_raw.shape[2]) if len(summary) else None)
        return

    ph = window_size if window_size_y is None else window_size_y
    pw = window_size
    with warnings.catch_warnings():  # ignore FutureWarning
        warnings.simplefilter("ignore")
        patches_raw = skimage.util.view_as_windows(img_raw, (ph, pw, img_raw.shape[2]), step=stride)
        n_w = patches_raw.shape[1]  # patch grid width, for computing the patch origins
        patches_raw = patches_raw.reshape([-1, ph, pw, img_raw.shape[2]])

        # samples for thresholding the amount of slices
        if limit_slices:
            sample = random.sample(range(patches_raw.shape[0]), min(n_thresh, patches_raw.shape[0]))
        else:
            sample = []

        kept = list()  # list of (patch index, y0, x0) of the retained patches
        for i in range(0, patches_raw.shape[0]):
            y0, x0 = (i // n_w) * stride, (i % n_w) * stride

            # TODO improve
            sum_image = np.sum(patches_raw[i], 2) / img_raw.shape[2]

            if bg_thresh > 0:
                # Convert the channel-averaged patch to uint8 for the GLCM.
                # Integer inputs are scaled by their dtype's maximum; float
                # inputs are expected in [0, 1].
                if np.issubdtype(img_raw.dtype, np.integer):
                    sum_image = sum_image / np.iinfo(img_raw.dtype).max
                sum_image = skimage.util.img_as_ubyte(np.clip(sum_image, 0, 1))
                g = skimage.feature.greycomatrix(sum_image, [1, 2], [0, np.pi / 2], normed=True, symmetric=True)
                # Patches more homogeneous than the threshold are considered
                # purely background and discarded
                hom = np.mean(skimage.feature.greycoprops(g, prop='homogeneity'))
                if hom > bg_thresh:
                    continue

            if fg_fraction > 0:
                foreground_fraction = np.count_nonzero(patches_raw[i]) / patches_raw[i].size
                if foreground_fraction < fg_fraction:
                    continue

            if limit_slices:
                if i in sample:
                    res = skimage.util.img_as_uint(patches_raw[i])  # Attention: precision loss
                    skimage.io.imsave(os.path.join(out_folder, "%d.tiff") % i, res, plugin='tifffile')
                    kept.append((i, y0, x0, ph, pw))
            else:
                res = skimage.util.img_as_uint(patches_raw[i])  # Attention: precision loss
                skimage.io.imsave(os.path.join(out_folder, "%d.tiff") % i, res, plugin='tifffile')
                kept.append((i, y0, x0, ph, pw))

    # Export the retained patches as an HDF5 dataset (shape: patches x height x width x channels)
    if h5_path is not None:
        _write_h5(h5_path, [skimage.util.img_as_uint(patches_raw[i]) for i, _, _, _, _ in kept], shape_hint=(ph, pw, img_raw.shape[2]))

    # Write a crop summary (one row per retained patch) that allows reproducing
    # exactly the same patches via the replay input
    if summary_path is not None:
        pd.DataFrame(
            {
                'index': [index for index, _, _, _, _ in kept],
                'y0': [y0 for _, y0, _, _, _ in kept],
                'x0': [x0 for _, _, x0, _, _ in kept],
                'height': [ph] * len(kept),
                'width': [pw] * len(kept),
            },
        ).to_csv(summary_path, sep='\t', index=False)


def _write_h5(h5_path, patches, shape_hint=None):
    if h5_path is None:
        return
    import h5py
    with h5py.File(h5_path, 'w') as f:
        if patches:
            f.create_dataset('patches', data=np.stack(patches), compression='gzip')
        else:
            # All patches were filtered out: write an empty dataset so the
            # declared output exists (shape per shape_hint if available)
            f.create_dataset('patches', shape=(0, *shape_hint) if shape_hint else (0,), dtype='uint16')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', type=argparse.FileType('r'), help='Input file')
    parser.add_argument('out_folder', help='Output directory')
    parser.add_argument('--stride', dest='stride', type=int, default=1, help='Applied stride')
    parser.add_argument('--window_size', dest='window_size', type=int, default=64, help='Size of resulting patches')
    parser.add_argument('--window_size_y', dest='window_size_y', type=int, default=None, help='Height of resulting patches (defaults to the patch size)')
    parser.add_argument('--bg_thresh', dest='bg_thresh', type=float, default=0, help='Skip background patches without information using a treshold')
    parser.add_argument('--fg_fraction', dest='fg_fraction', type=float, default=0, help='Skip patches with a lower fraction of non-zero pixels')
    parser.add_argument('--n_thresh', dest='n_thresh', type=int, default=5000, help='Maximum number of slices to retain')
    parser.add_argument('--seed', dest='seed', type=int, default=None, help='Seed for random choice of slices')
    parser.add_argument('--h5_path', dest='h5_path', default=None, help='Output path of the HDF5 patch stack')
    parser.add_argument('--summary_path', dest='summary_path', default=None, help='Output path of the crop summary')
    parser.add_argument('--replay_summary', dest='replay_summary', default=None, help='Crop summary to replay (all tiling parameters are ignored)')
    args = parser.parse_args()

    slice_image(
        args.input_file.name,
        args.out_folder,
        stride=args.stride,
        window_size=args.window_size,
        window_size_y=args.window_size_y,
        bg_thresh=args.bg_thresh,
        fg_fraction=args.fg_fraction,
        limit_slices=args.n_thresh > 0,
        n_thresh=args.n_thresh,
        seed=args.seed,
        h5_path=args.h5_path,
        summary_path=args.summary_path,
        replay_summary=args.replay_summary,
    )
