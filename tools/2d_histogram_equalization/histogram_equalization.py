import argparse
import sys

import giatools.io
import numpy as np
import skimage.exposure
import skimage.io
import skimage.util


def rescale(img):
    assert np.issubdtype(img.dtype, np.floating), str(img.dtype)  # sanity check
    img = img - img.min()
    return img / img.max() if img.max() != 0 else 1


def clahe(img_raw, kernel_size=None, clip_limit=None, nbins=None):
    # Only forward the parameters that were explicitly set, so that leaving a
    # parameter empty keeps the output identical to the scikit-image defaults
    # (Galaxy-compatible change).
    kwargs = {}
    if kernel_size is not None:
        kwargs['kernel_size'] = kernel_size
    if clip_limit is not None:
        kwargs['clip_limit'] = clip_limit
    if nbins is not None:
        kwargs['nbins'] = nbins
    return skimage.exposure.equalize_adapthist(img_raw, **kwargs)  # produces image with values in [0, 1]


hOptions = {
    'default': lambda img_raw, **kwargs: rescale(skimage.exposure.equalize_hist(img_raw)),  # rescale needed for values to be in [0, 1]
    'clahe': clahe,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Histogram equalization')
    parser.add_argument('input_file', type=argparse.FileType('r'), default=sys.stdin, help='input file')
    parser.add_argument('out_file', type=argparse.FileType('w'), default=sys.stdin, help='out file (TIFF)')
    parser.add_argument('h_type', choices=hOptions.keys(), help='histogram equalization method')
    parser.add_argument('--kernel_size', type=int, default=None, help='size of the local context window in pixels (CLAHE only)')
    parser.add_argument('--clip_limit', type=float, default=None, help='clipping limit (CLAHE only)')
    parser.add_argument('--nbins', type=int, default=None, help='number of bins for the image histogram (CLAHE only)')
    args = parser.parse_args()

    img_in = giatools.io.imread(args.input_file.name)
    res = hOptions[args.h_type](img_in, kernel_size=args.kernel_size, clip_limit=args.clip_limit, nbins=args.nbins)
    res = skimage.util.img_as_uint(res)
    skimage.io.imsave(args.out_file.name, res, plugin="tifffile")
