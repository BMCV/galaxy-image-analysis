"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

"""

import argparse

import numpy as np
import skimage.io
import tifffile
from skimage.exposure import rescale_intensity


def robust_min_max_norm(image, max_percentile=99.9999):
    """Normalize image intensities robustly to the range [0, 1].

    Parameters
    ----------
    image
        Input image.
    max_percentile: float
        Pixel intensity percentile to use instead of the maximum pixel
        intensity. This makes the method robust to bright outliers.

    Returns
    -------
    Normalized image (float32, intensity range [0, 1]).
    """
    # Clip intensities to the interval [0, max intensity] to avoid negative
    # values (which may be introduced, e.g., by registration algorithms)
    image = np.clip(image, 0, None)

    image = rescale_intensity(
        image.astype(np.float32),
        in_range=(image.min(), np.percentile(image, max_percentile)),
        out_range=(0.0, 1.0))

    # The transformation above may generate max values slightly higher than
    # 1.0 (1.0000001, for example), which causes errors downstream
    return np.clip(image, 0, 1)


def main():
    parser = argparse.ArgumentParser(description="Normalize image intensities to the range [0, 1] robustly")
    parser.add_argument("input_image", help="Path to the input image")
    parser.add_argument("output", help="Path to the normalized output image")
    parser.add_argument("--max_percentile", type=float, default=99.9999,
                        help="Pixel intensity percentile used instead of the maximum intensity (robust against bright outliers)")
    args = parser.parse_args()

    image = skimage.io.imread(args.input_image)
    image = robust_min_max_norm(image, args.max_percentile)
    tifffile.imwrite(args.output, image)


if __name__ == "__main__":
    main()
