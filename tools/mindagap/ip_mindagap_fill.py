#!/usr/bin/env python
# Written for the Biomedical Computer Vision Group (BMCV), Heidelberg University.
#
# Runs the grid gap filling of the mindagap package on an input image and
# rewrites the result without compression: mindagap saves the filled image via
# OpenCV, which encodes TIFFs with LZW compression by default. Decoding such
# TIFFs with tifffile requires the optional imagecodecs package, which is not
# part of the mindagap environment, so the image is re-written as an
# uncompressed TIFF that any reader can decode.
#
# Usage: ip_mindagap_fill.py INPUT BOX_SIZE ROUNDS -xt X_TILESIZE
#        [-yt Y_TILESIZE] --output OUTPUT

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import cv2


def main():
    parser = argparse.ArgumentParser(
        description='Run mindagap grid gap filling and write the result as an uncompressed TIFF.',
    )
    parser.add_argument('input', help='Path to the input image')
    parser.add_argument('box_size', type=int, help='Size of the Gaussian blur kernel used to fill the gaps')
    parser.add_argument('rounds', type=int, help='Number of Gaussian blur rounds')
    parser.add_argument('-xt', '--xtilesize', type=int, required=True, help='Distance between gridlines on the X axis')
    parser.add_argument('-yt', '--ytilesize', type=int, help='Distance between gridlines on the Y axis')
    parser.add_argument('--output', required=True, help='Path to the uncompressed output image')
    args = parser.parse_args()

    executable = shutil.which('mindagap.py')
    if executable is None:
        sys.exit("The mindagap entry point 'mindagap.py' was not found on the PATH")
    command = [
        sys.executable, executable, args.input,
        str(args.box_size), str(args.rounds),
        '-xt', str(args.xtilesize),
    ]
    if args.ytilesize is not None:
        command += ['-yt', str(args.ytilesize)]
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(result.returncode)

    # mindagap writes the filled image next to the input, with a "_gridfilled" suffix
    stem, extension = os.path.splitext(args.input)
    gridfilled = stem + '_gridfilled' + extension
    image = cv2.imread(gridfilled, cv2.IMREAD_UNCHANGED)
    if image is None:
        sys.exit("Could not read the image written by mindagap: '%s'" % gridfilled)

    # OpenCV selects the image writer by file extension, but the output path
    # (a Galaxy dataset) does not have a known extension; write to a temporary
    # TIFF file next to the output and move it into place afterwards
    descriptor, temporary = tempfile.mkstemp(suffix='.tiff', dir=os.path.dirname(args.output) or '.')
    os.close(descriptor)
    try:
        if not cv2.imwrite(temporary, image, [int(cv2.IMWRITE_TIFF_COMPRESSION), 1]):
            sys.exit("Could not write the output image: '%s'" % args.output)
        os.replace(temporary, args.output)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


if __name__ == '__main__':
    main()
