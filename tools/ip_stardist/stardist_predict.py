#!/usr/bin/env python3

"""Run StarDist 2D instance segmentation on a TIFF image."""

import argparse
import pathlib

from csbdeep.utils import normalize
from imageio import imread
from stardist.models import StarDist2D
from tifffile import imwrite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='Input TIFF image')
    parser.add_argument('output', help='Output label mask TIFF')
    parser.add_argument('model', help='Pretrained model name or path to a model directory')
    parser.add_argument('n_tiles_y', type=int, help='Number of tiles along Y')
    parser.add_argument('n_tiles_x', type=int, help='Number of tiles along X')
    args = parser.parse_args()

    if pathlib.Path(args.model).is_dir():
        model = StarDist2D(None, name=args.model)
    else:
        model = StarDist2D.from_pretrained(args.model)

    image = imread(args.input)
    if image.ndim == 2:
        n_tiles = (args.n_tiles_y, args.n_tiles_x)
    elif image.ndim == 3:
        # Channels must not be tiled; StarDist expects one entry per axis.
        n_tiles = (args.n_tiles_y, args.n_tiles_x, 1)
    else:
        raise ValueError('Expected a 2-D grayscale or 3-D RGB image')

    image = normalize(image, 1, 99.8)
    labels, _ = model.predict_instances(image, n_tiles=n_tiles)
    imwrite(args.output, labels, compress=3)


if __name__ == '__main__':
    main()
