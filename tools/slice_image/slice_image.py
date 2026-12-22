import argparse
import os.path
import random
import warnings

import giatools
import numpy as np
import skimage.feature
import skimage.util


def slice_image(
    input_file,
    out_folder,
    window_size=64,
    window_size_y=None,
    stride=1,
    bg_thresh=0,
    foreground_mask=None,
    fg_fraction=0,
    limit_slices=False,
    n_thresh=5000,
    seed=0,
    h5_path=None,
):

    random.seed(seed)

    img = giatools.Image.read(input_file, normalize_axes='YXC')
    img_raw = np.asarray(img.data)

    mask = None
    if foreground_mask is not None:
        mask = giatools.Image.read(foreground_mask, normalize_axes='YX')
        mask = np.asarray(mask.data) != 0
        if mask.shape != img_raw.shape[:2]:
            raise ValueError(
                f'The foreground mask dimensions {mask.shape} do not match the input image dimensions {img_raw.shape[:2]}',
            )
    elif fg_fraction > 0:
        raise ValueError('A foreground mask is required when a minimum foreground fraction is specified')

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

        kept = list()  # list of patch indices of the retained patches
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
                g = skimage.feature.graycomatrix(sum_image, [1, 2], [0, np.pi / 2], normed=True, symmetric=True)
                # Patches more homogeneous than the threshold are considered
                # purely background and discarded
                hom = np.mean(skimage.feature.graycoprops(g, prop='homogeneity'))
                if hom > bg_thresh:
                    continue

            if mask is not None:
                foreground_fraction = np.count_nonzero(mask[y0:y0 + ph, x0:x0 + pw]) / (ph * pw)
                if foreground_fraction < fg_fraction:
                    continue

            if not limit_slices or i in sample:
                giatools.Image(
                    data=patches_raw[i],
                    axes=img.axes,
                    metadata=img.metadata,
                ).normalize_axes_like(
                    img.original_axes,
                ).write(
                    os.path.join(out_folder, "%d.tiff") % i,
                )
                kept.append(i)

    # Export the retained patches as an HDF5 dataset (shape: patches x height x width x channels)
    if h5_path is not None:
        _write_h5(
            h5_path,
            [patches_raw[i] for i in kept],
            shape_hint=(ph, pw, img_raw.shape[2]),
            dtype=img_raw.dtype,
        )


def _write_h5(h5_path, patches, shape_hint=None, dtype=np.uint16):
    if h5_path is None:
        return
    import h5py
    with h5py.File(h5_path, 'w') as f:
        if patches:
            f.create_dataset('patches', data=np.stack(patches), compression='gzip')
        else:
            # All patches were filtered out: write an empty dataset so the
            # declared output exists (shape per shape_hint if available)
            f.create_dataset('patches', shape=(0, *shape_hint) if shape_hint else (0,), dtype=dtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', type=argparse.FileType('r'), help='Input file')
    parser.add_argument('out_folder', help='Output directory')
    parser.add_argument('--stride', dest='stride', type=int, default=16, help='Applied stride')
    parser.add_argument('--window_size', dest='window_size', type=int, default=64, help='Width of resulting patches')
    parser.add_argument('--window_size_y', dest='window_size_y', type=int, default=None, help='Height of resulting patches (defaults to the patch width)')
    parser.add_argument('--bg_thresh', dest='bg_thresh', type=float, default=0, help='Skip background patches without information using a threshold')
    parser.add_argument('--foreground_mask', dest='foreground_mask', default=None, help='Optional single-channel foreground mask image')
    parser.add_argument('--fg_fraction', dest='fg_fraction', type=float, default=0, help='Skip patches with a lower fraction of foreground mask pixels')
    parser.add_argument('--n_thresh', dest='n_thresh', type=int, default=0, help='Maximum number of slices to retain (0 for no limit)')
    parser.add_argument('--seed', dest='seed', type=int, default=0, help='Seed for random choice of slices')
    parser.add_argument('--h5_path', dest='h5_path', default=None, help='Output path of the HDF5 patch stack')
    args = parser.parse_args()

    slice_image(
        args.input_file.name,
        args.out_folder,
        stride=args.stride,
        window_size=args.window_size,
        window_size_y=args.window_size_y,
        bg_thresh=args.bg_thresh,
        foreground_mask=args.foreground_mask,
        fg_fraction=args.fg_fraction,
        limit_slices=args.n_thresh > 0,
        n_thresh=args.n_thresh,
        seed=args.seed,
        h5_path=args.h5_path,
    )
