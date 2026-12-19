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


def _read_mask(path, expected_shape):
    mask, _, _ = giatools.io.imreadraw(path)
    mask = np.asarray(mask)
    if mask.ndim == 3:
        if mask.shape[2] != 1:
            raise ValueError('The foreground mask must be a single-channel image')
        mask = mask[:, :, 0]
    elif mask.ndim != 2:
        raise ValueError('The foreground mask must be a 2-D single-channel image')
    if mask.shape != expected_shape:
        raise ValueError(
            f'The foreground mask dimensions {mask.shape} do not match the input image dimensions {expected_shape}',
        )
    return mask != 0


def _windows(img, patch_height, patch_width, stride, pad):
    height, width, channels = img.shape
    if pad:
        # Exhaustive tiling: emit a window at every grid position, including
        # partial windows at the right/bottom image edges, which are zero-padded
        # to the full window size. The window index is the row-major grid index.
        n_rows = math.ceil(height / stride)
        n_cols = math.ceil(width / stride)
        for index in range(n_rows * n_cols):
            y, x = (index // n_cols) * stride, (index % n_cols) * stride
            patch = img[y:y + patch_height, x:x + patch_width]
            pad_y = max(0, patch_height - patch.shape[0])
            pad_x = max(0, patch_width - patch.shape[1])
            if pad_y > 0 or pad_x > 0:
                patch = np.pad(patch, ((0, pad_y), (0, pad_x), (0, 0)), mode='constant')
            yield index, y, x, patch
    else:
        # Original behaviour: only full windows are generated (partial edge
        # windows are omitted). The window index is the row-major index of the
        # sliding-window view.
        with warnings.catch_warnings():  # ignore FutureWarning
            warnings.simplefilter("ignore")
            patches_raw = skimage.util.view_as_windows(img, (patch_height, patch_width, channels), step=stride)
            n_cols = patches_raw.shape[1]
            patches_raw = patches_raw.reshape([-1, patch_height, patch_width, channels])
        for index, patch in enumerate(patches_raw):
            y, x = (index // n_cols) * stride, (index % n_cols) * stride
            yield index, y, x, patch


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
    n_thresh=0,
    seed=0,
    h5_path=None,
    pad=False,
    coordinates=None,
):

    random.seed(seed)

    img_raw, _, _ = giatools.io.imreadraw(input_file)
    img_raw = np.asarray(img_raw)
    if img_raw.ndim == 2:
        img_raw = img_raw[:, :, np.newaxis]  # (Y, X) -> (Y, X, 1)

    mask = None
    if foreground_mask is not None:
        mask = _read_mask(foreground_mask, img_raw.shape[:2])
    elif fg_fraction > 0:
        raise ValueError('A foreground mask is required when a minimum foreground fraction is specified')

    ph = window_size if window_size_y is None else window_size_y
    pw = window_size

    if pad:
        total = math.ceil(img_raw.shape[0] / stride) * math.ceil(img_raw.shape[1] / stride)
    elif img_raw.shape[0] < ph or img_raw.shape[1] < pw:
        total = 0
    else:
        total = ((img_raw.shape[0] - ph) // stride + 1) * ((img_raw.shape[1] - pw) // stride + 1)

    # samples for thresholding the amount of slices
    if limit_slices and n_thresh > 0:
        sample = set(random.sample(range(total), min(n_thresh, total)))
    else:
        sample = None

    h5_patches = []
    coordinates_rows = []
    for index, y, x, patch in _windows(img_raw, ph, pw, stride, pad):
        # TODO improve
        sum_image = np.sum(patch, 2) / img_raw.shape[2]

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
            mask_patch = mask[y:y + ph, x:x + pw]
            if pad and (mask_patch.shape[0] < ph or mask_patch.shape[1] < pw):
                mask_patch = np.pad(
                    mask_patch,
                    ((0, max(0, ph - mask_patch.shape[0])), (0, max(0, pw - mask_patch.shape[1]))),
                    mode='constant',
                )
            foreground_fraction = np.count_nonzero(mask_patch) / (ph * pw)
            if foreground_fraction < fg_fraction:
                continue

        if limit_slices and index not in sample:
            continue

        res = skimage.util.img_as_uint(patch)  # Attention: precision loss
        if res.ndim == 3 and res.shape[2] == 1:
            # single-channel patches are saved as 2D images
            res = res[:, :, 0]
        skimage.io.imsave(os.path.join(out_folder, "%d.tiff") % index, res, plugin='tifffile')

        if h5_path is not None:
            h5_patches.append(skimage.util.img_as_uint(patch))

        # ROI of the window in the original image (before any padding)
        coordinates_rows.append((
            index,
            y,
            x,
            min(y + ph, img_raw.shape[0]),
            min(x + pw, img_raw.shape[1]),
        ))

    if h5_path is not None:
        _write_h5(h5_path, h5_patches, shape_hint=(ph, pw, img_raw.shape[2]))

    if coordinates is not None:
        with open(coordinates, 'w') as fh:
            fh.write('tile_id\ty_min\tx_min\ty_max\tx_max\n')
            for row in coordinates_rows:
                fh.write('\t'.join(str(value) for value in row) + '\n')


def _write_h5(h5_path, patches, shape_hint=None):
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
    parser.add_argument('--stride', dest='stride', type=int, default=16, help='Applied stride')
    parser.add_argument('--window_size', dest='window_size', type=int, default=64, help='Width of resulting patches')
    parser.add_argument('--window_size_y', dest='window_size_y', type=int, default=None, help='Height of resulting patches (defaults to the patch width)')
    parser.add_argument('--bg_thresh', dest='bg_thresh', type=float, default=0, help='Skip background patches without information using a threshold')
    parser.add_argument('--foreground_mask', dest='foreground_mask', default=None, help='Optional single-channel foreground mask image')
    parser.add_argument('--fg_fraction', dest='fg_fraction', type=float, default=0, help='Skip patches with a lower fraction of foreground mask pixels')
    parser.add_argument('--n_thresh', dest='n_thresh', type=int, default=0, help='Maximum number of slices to retain (0 for no limit)')
    parser.add_argument('--seed', dest='seed', type=int, default=0, help='Seed for random choice of slices')
    parser.add_argument('--h5_path', dest='h5_path', default=None, help='Output path of the HDF5 patch stack')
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
        window_size_y=args.window_size_y,
        bg_thresh=args.bg_thresh,
        foreground_mask=args.foreground_mask,
        fg_fraction=args.fg_fraction,
        limit_slices=args.n_thresh > 0,
        n_thresh=args.n_thresh,
        seed=args.seed,
        h5_path=args.h5_path,
        pad=args.pad,
        coordinates=args.coordinates,
    )
