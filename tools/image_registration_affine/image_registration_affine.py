"""
Copyright 2021-2022 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

"""
import argparse

import giatools
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.signal import convolve2d
from skimage.color import rgb2gray, rgba2rgb
from skimage.filters import gaussian
from skimage.transform import ProjectiveTransform, rescale


def _stackcopy(a, b):
    if a.ndim == 3:
        a[:] = b[:, :, np.newaxis]
    else:
        a[:] = b


def warp_coords_batch(coord_map, shape, dtype=np.float64, batch_size=1000000):
    rows, cols = shape[0], shape[1]
    coords_shape = [len(shape), rows, cols]
    if len(shape) == 3:
        coords_shape.append(shape[2])
    coords = np.empty(coords_shape, dtype=dtype)

    tf_coords = np.indices((cols, rows), dtype=dtype).reshape(2, -1).T

    for i in range(0, (tf_coords.shape[0] // batch_size + 1)):
        tf_coords[batch_size * i:batch_size * (i + 1)] = coord_map(tf_coords[batch_size * i:batch_size * (i + 1)])
    tf_coords = tf_coords.T.reshape((-1, cols, rows)).swapaxes(1, 2)

    _stackcopy(coords[1, ...], tf_coords[0, ...])
    _stackcopy(coords[0, ...], tf_coords[1, ...])
    if len(shape) == 3:
        coords[2, ...] = range(shape[2])

    return coords


def _params_to_tmat(params, mode):
    """Build a homogeneous 3x3 transformation matrix from the flat parameter vector."""
    tmat = np.eye(3)
    if mode == 'translation':
        tmat[0, 2] = params[0]
        tmat[1, 2] = params[1]
    else:
        tmat[0, :] = params.take([0, 1, 2])
        tmat[1, :] = params.take([3, 4, 5])
    return tmat


def compute_affine_registration_residuals(params, moving, fixed, metric='mae', mode='affine'):
    """
    Compute per-pixel residuals for affine image registration.

    An affine transformation matrix is first constructed from `params`. It is then used to map pixel
    coordinates in the `fixed` image to sampling coordinates in the `moving` image. Moving-image
    samples outside the image are handled using nearest-edge values.
    """
    tmat = _params_to_tmat(params, mode)
    trans = ProjectiveTransform(matrix=tmat)
    warped_coords = warp_coords_batch(trans, fixed.shape)
    t = map_coordinates(moving, warped_coords, mode='nearest')
    f = fixed

    if metric == 'mse':
        err = (t - f) ** 2

    elif metric == 'mae':
        err = (t - f)

    elif metric == 'lcc':
        sum_filt = np.ones((9, 9))
        win_size = 81

        t_sum = convolve2d(t, sum_filt, mode='same', boundary='symm')
        f_sum = convolve2d(f, sum_filt, mode='same', boundary='symm')
        t2_sum = convolve2d(t * t, sum_filt, mode='same', boundary='symm')
        f2_sum = convolve2d(f * f, sum_filt, mode='same', boundary='symm')
        tf_sum = convolve2d(t * f, sum_filt, mode='same', boundary='symm')

        cross = tf_sum - f_sum * t_sum / win_size
        t_var = t2_sum - t_sum * t_sum / win_size
        f_var = f2_sum - f_sum * f_sum / win_size
        cc = cross * cross / (t_var * f_var + 1e-5)
        err = 1 - cc

    return err.flatten()


def read_img_as_gray(fn):
    im = giatools.Image.read(fn, normalize_axes='YXC')
    data = np.asarray(im.data)
    match data.shape[im.axes.index('C')]:
        case 1:
            data = data[:, :, 0]
        case 3:
            data = rgb2gray(data)
        case 4:
            data = rgb2gray(rgba2rgb(data))
        case _:
            raise ValueError(
                'This tool only supports single-channel images and '
                'multi-channel images with 3 or 4 channels (RGB, RGBA).'
            )
    return data.astype(float)


def convert_intensities(image, intensity_conversion):
    match intensity_conversion:
        case '':
            pass
        case 'max-norm':
            image = image / (np.abs(image).max() + 1e-8)  # avoid division by zero
        case '0-1-norm':
            image = image - image.min()
            image = image / (image.max() + 1e-8)  # avoid division by zero
        case 'z-transform':
            image = image - image.mean()
            image = image / (image.std() + 1e-8)  # avoid division by zero
        case _:
            raise ValueError(f'Unknown intensity conversion: "{intensity_conversion}"')
    return image


def image_registration(fn_moving, fn_fixed, fn_out, smooth_sigma=3, metric='lcc', mode='affine', downsample=1, intensity_conversion=''):
    moving = convert_intensities(read_img_as_gray(fn_moving), intensity_conversion)
    fixed = convert_intensities(read_img_as_gray(fn_fixed), intensity_conversion)

    moving = gaussian(moving, sigma=smooth_sigma)
    fixed = gaussian(fixed, sigma=smooth_sigma)

    if downsample > 1:
        moving = rescale(moving, 1.0 / downsample, anti_aliasing=True)
        fixed = rescale(fixed, 1.0 / downsample, anti_aliasing=True)

    if mode == 'translation':
        x0 = np.array([0, 0], dtype='float64')
    else:
        x0 = np.array([1, 0, 0, 0, 1, 0], dtype='float64')
    result = least_squares(compute_affine_registration_residuals, x0, args=(moving, fixed, metric, mode))

    tmat = _params_to_tmat(result.x, mode)

    if downsample > 1:
        # The transformation was estimated on downsampled images; express it in
        # full-resolution coordinates: T_full = S @ T_small @ S^-1 with S = downsample * I.
        scale = np.diag([float(downsample), float(downsample), 1.0])
        tmat = scale @ tmat @ np.linalg.inv(scale)

    tmat = np.linalg.inv(tmat)

    pd.DataFrame(tmat).to_csv(fn_out, header=None, index=False, sep="\t")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Estimate the transformation matrix")
    parser.add_argument("fn_moving", help="Path to the moving image")
    parser.add_argument("fn_fixed", help="Path to the fixed (reference) image")
    parser.add_argument("fn_tmat", help="Path to the output file for saving the transformation matrix")
    parser.add_argument("sigma", type=float, help="Sigma of Gaussian filter for smoothing input images")
    parser.add_argument("metric", help="Image similarity metric")
    parser.add_argument("mode", nargs="?", default="affine", choices=["affine", "translation"],
                        help="Transformation model: 'affine' (6 degrees of freedom) or 'translation' (rigid shift, 2 degrees of freedom)")
    parser.add_argument("downsample", nargs="?", type=int, default=1,
                        help="Estimate the transformation on images downsampled by this factor (default: 1, no downsampling)")
    parser.add_argument("intensity_conversion", nargs="?", default="", choices=["", "max-norm", "0-1-norm", "z-transform"],
                        help="Conversion of image intensities")
    args = parser.parse_args()

    image_registration(args.fn_moving, args.fn_fixed, args.fn_tmat, args.sigma, args.metric, args.mode, args.downsample, args.intensity_conversion)
