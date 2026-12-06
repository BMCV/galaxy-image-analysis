#!/usr/bin/env python3
## Written by Kresimir Bestak and Florian Wuennemann and released under the MIT license
# Most of the HDF5 export code by Joshua Hess from the labsyspharm/mcmicro-ilastik repo:
# https://github.com/labsyspharm/mcmicro-ilastik

## Export an image stack as TIFF or HDF5 training crops (tiles) for ilastik,
## and optionally draw random non-overlapping crops for training.

import argparse
import ast
import os
import pathlib
import random
import time

import h5py
import numpy as np
import tifffile
from skimage import filters


def select_crops(im_nuc, crop_size, crop_amount, nonzero_fraction):
    """Draw random non-overlapping crops whose nuclei-channel signal passes the
    nonzero-fraction test. Returns a list of ((h_up, h_down), (w_lt, w_rt)) tuples."""
    thresh = filters.threshold_otsu(im_nuc)
    # Track previous crops as (h_up, h_down, w_lt, w_rt) tuples
    previous_crops = []
    crops = []
    count = 1
    while count < crop_amount + 1:
        # Get random height value that falls within crop range of the edges
        extension_h = crop_size[0] // 2
        h = random.randint(extension_h, im_nuc.shape[0] - extension_h)
        h_up, h_down = h - extension_h, h + extension_h
        # Get random width value that falls within crop range of the edges
        extension_w = crop_size[1] // 2
        w = random.randint(extension_w, im_nuc.shape[1] - extension_w)
        w_lt, w_rt = w - extension_w, w + extension_w
        # Check if the new crop overlaps with any previous crop
        overlap = False
        for prev_h_up, prev_h_down, prev_w_lt, prev_w_rt in previous_crops:
            if not (h_down <= prev_h_up or h_up >= prev_h_down or w_rt <= prev_w_lt or w_lt >= prev_w_rt):
                overlap = True
                break
        # If overlap, try again. Otherwise, save the crop and continue
        if overlap:
            continue
        # Check to see if the crop passes the nonzero fraction test
        crop = im_nuc[h_up:h_down, w_lt:w_rt]
        if (crop > thresh).sum() / (crop.shape[0] * crop.shape[1]) >= nonzero_fraction:
            # Add one to the counter and record the crop coordinates
            count += 1
            previous_crops.append((h_up, h_down, w_lt, w_rt))
            crops.append(((h_up, h_down), (w_lt, w_rt)))
    return crops


def load_crops_from_summary(path):
    """Read crop coordinates from a previously written crop summary (a dict
    literal mapping {stem}_cropN to [(h_up, h_down), (w_lt, w_rt)]) so crops
    can be reproduced deterministically — e.g. to export the same tiles as
    HDF5 for ilastik training and as TIFF for QC."""
    with open(path) as handle:
        indices = ast.literal_eval(handle.read().strip())
    return [tuple(coords) for coords in indices.values()]


def write_crop_summary(crops, output_dir, im_stem):
    # Export the indices to a text file to track the cropped regions
    indices = {}
    for count, ((h_up, h_down), (w_lt, w_rt)) in enumerate(crops, start=1):
        indices.update({im_stem + "_crop" + str(count): [(h_up, h_down), (w_lt, w_rt)]})
    summary = open(pathlib.Path(os.path.join(output_dir, im_stem) + "_CropSummary.txt"), "w")
    summary.write(str(indices))
    summary.close()


def export_hdf5(input_path, output_dir, num_channels, nuclei_index, crop, crop_size, crop_amount, nonzero_fraction, crops=None):
    """Export a large ome.tiff image as an hdf5 image in the zyxc layout ilastik
    expects, and optionally draw random non-overlapping crops from it for
    training a pixel classification or multicut model (adapted from the
    labsyspharm/mcmicro-ilastik code)."""

    # Create a pathlib object for the image name
    im_name = pathlib.Path(input_path)
    # Get the image name (remove ".ome")
    im_stem = im_name.stem.replace(".ome", "")
    # Create hdf5 name
    h5_name = im_stem + ".hdf5"

    # Check if the number of channels is even or odd
    if (num_channels % 2) == 0:
        step = 2
    else:
        step = 1

    # Read the tif image - Reads the image as cyx
    print("Reading " + im_name.stem + "...")
    tif = tifffile.TiffFile(im_name)
    # Set the index for the loop
    idx = 0
    for i in range(int(num_channels / step)):
        # Get the channel indices based on the step
        chan_idx = list(range(0, num_channels))[idx : idx + step]
        # Convert the tifffile object to array
        im = tif.asarray(series=0, key=chan_idx)
        # Check to see what step size is (if step is 1, tiffile will not read color channel, only width and height)
        if step != 1:
            # Swap the axes to be in the order zyxc for ilastik
            im = np.swapaxes(im, 0, 2)
            # Swap the axes to be in the order zyxc for ilastik
            im = np.swapaxes(im, 0, 1)
            # Reshape the array
            im = im.reshape((1, im.shape[0], im.shape[1], im.shape[2]))
        else:
            # Add a color axis when reshaping instead
            im = im.reshape((1, im.shape[0], im.shape[1], 1))
        # Create an hdf5 dataset if idx is 0 plane
        if idx == 0:
            # Create hdf5
            h5 = h5py.File(pathlib.Path(os.path.join(output_dir, h5_name)), "w")
            h5.create_dataset(str(im_stem), data=im[:, :, :, :], chunks=True, maxshape=(1, None, None, None))
            h5.close()
        else:
            # Append hdf5 dataset
            h5 = h5py.File(pathlib.Path(os.path.join(output_dir, h5_name)), "a")
            # Add step size to the z axis
            h5[str(im_stem)].resize((idx + step), axis=3)
            # Add the image to the new channels
            h5[str(im_stem)][:, :, :, idx : idx + step] = im[:, :, :, :]
            h5.close()
        # Update the index
        idx = idx + step
    # Finished exporting the image
    print("Finished exporting image")

    # Optional to crop out regions for ilastik training
    if crops is None and crop:
        # Get the 0-based index of the nuclei channel (user-facing 1-based indexing)
        nuclei_index = nuclei_index - 1
        # Read back the exported image
        full_h5 = h5py.File(pathlib.Path(os.path.join(output_dir, h5_name)), "r")
        im_nuc = full_h5[str(im_stem)][:, :, :, nuclei_index][0]
        im = full_h5[str(im_stem)][:, :, :, :]
        # Draw the crops
        crops = select_crops(im_nuc, crop_size, crop_amount, nonzero_fraction)
        full_h5.close()
    if crops is not None:
        # Read back the exported image
        full_h5 = h5py.File(pathlib.Path(os.path.join(output_dir, h5_name)), "r")
        im = full_h5[str(im_stem)][:, :, :, :]
        # Export the crops to hdf5
        for count, ((h_up, h_down), (w_lt, w_rt)) in enumerate(crops, start=1):
            crop_name = pathlib.Path(os.path.join(output_dir, (im_stem + "_crop" + str(count) + ".hdf5")))
            print("Writing " + crop_name.stem + ".hdf5...")
            crop = im[:, h_up:h_down, w_lt:w_rt, :]
            h5_crop = h5py.File(crop_name, "w")
            h5_crop.create_dataset(str(im_stem) + "_" + str(count), data=crop, chunks=True)
            h5_crop.close()
            print("Finished exporting " + crop_name.stem + ".hdf5")
        full_h5.close()
        write_crop_summary(crops, output_dir, im_stem)


def export_tiff(input_path, output_dir, overview_path, nuclei_index, crop, crop_size, crop_amount, nonzero_fraction, crops=None):
    """Draw random non-overlapping crops from the image stack as TIFF images
    (all channels) and create an overview PNG with the crop regions outlined
    and numbered (adapted from the labsyspharm/mcmicro-ilastik code)."""
    # Import matplotlib lazily (and force a non-interactive backend), so the
    # HDF5 export path does not require it
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    im_stem = pathlib.Path(input_path).stem.replace(".ome", "")

    ## Read in tiff image
    tiff_image = tifffile.imread(input_path)
    if len(tiff_image.shape) == 2:
        tiff_image = np.expand_dims(tiff_image, axis=0)

    if crops is None and crop:
        # Get the 0-based index of the nuclei channel (user-facing 1-based indexing)
        im_nuc = tiff_image[nuclei_index - 1]
        # Draw the crops
        crops = select_crops(im_nuc, crop_size, crop_amount, nonzero_fraction)
    crops = crops or []

    ## Create a plot with all crop regions highlighted on the full image for easier selection
    # Create a maximum projection of the channels in tiff_image
    tiff_image_max = np.max(tiff_image, axis=0)
    plt.imshow(tiff_image_max, cmap="gray")
    for index, ((h_up, h_down), (w_lt, w_rt)) in enumerate(crops, start=1):
        crop_image = tiff_image[:, h_up:h_down, w_lt:w_rt]
        # Squeeze a singleton channel axis and write with explicit axes so the
        # layout is unambiguous (a bare imsave would produce a "QYX" series with
        # an unknown leading axis that downstream readers interpret
        # inconsistently; Galaxy-compatible change).
        if crop_image.shape[0] == 1:
            crop_image = crop_image[0]
            tifffile.imwrite(os.path.join(output_dir, f"{im_stem}_crop{index}.tiff"), crop_image)
        else:
            tifffile.imwrite(
                os.path.join(output_dir, f"{im_stem}_crop{index}.tiff"), crop_image, metadata={"axes": "CYX"}
            )
        plt.plot(
            [w_lt, w_rt, w_rt, w_lt, w_lt],
            [h_up, h_up, h_down, h_down, h_up],
            "red",
            linewidth=1,
        )
        plt.text(w_lt, h_up, str(index), color="white")  # add a label to each box with index of the crop
    # Save as PNG explicitly: Galaxy passes an extensionless .dat output path,
    # so the format cannot be inferred from the file name
    plt.savefig(overview_path, format="png", dpi=300)

    if crops:
        write_crop_summary(crops, output_dir, im_stem)


if __name__ == "__main__":
    # Add an argument parser with arguments for the input image, the output directory and
    # the crop generation parameters
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", help="Input image stack (TIFF).")
    parser.add_argument("-o", "--output", help="Output directory for the crops and the crop summary.")
    parser.add_argument("-f", "--format", choices=["tiff", "hdf5"], default="tiff", help="Crop output format.")
    parser.add_argument("--overview", help="Output path of the overview PNG (TIFF format only).")
    parser.add_argument("--num_channels", type=int, default=1, help="Number of image channels to export into the HDF5 file.")
    parser.add_argument("--nuclei_index", type=int, default=1, help="1-based index of the nuclei channel.")
    parser.add_argument("--crop", action="store_true", default=False)
    parser.add_argument("--no-crop", dest="crop", action="store_false")
    parser.add_argument("--crop_summary", default=None, help="Crop summary from a previous run; crops are drawn at exactly these coordinates (deterministic) instead of at random.")
    parser.add_argument("--crop_size", type=int, nargs=2, help="Crop size X and Y in pixels.")
    parser.add_argument("--crop_amount", type=int, help="Number of non-overlapping crops to draw.")
    parser.add_argument("--nonzero_fraction", type=float, help="Minimum fraction of pixels above the Otsu threshold of the nuclei channel.")
    parser.add_argument("--version", action="version", version="0.1.0")
    args = parser.parse_args()

    # Run script
    st = time.time()
    # Reuse crop coordinates from a summary when given (deterministic crops)
    crops = load_crops_from_summary(args.crop_summary) if args.crop_summary else None
    if crops is not None:
        args.crop = True
    if args.format == "hdf5":
        export_hdf5(
            args.input,
            args.output,
            args.num_channels,
            args.nuclei_index,
            args.crop,
            args.crop_size,
            args.crop_amount,
            args.nonzero_fraction,
            crops,
        )
    else:
        export_tiff(
            args.input,
            args.output,
            args.overview,
            args.nuclei_index,
            args.crop,
            args.crop_size,
            args.crop_amount,
            args.nonzero_fraction,
            crops,
        )
    rt = time.time() - st
    print(f"Script finished in {rt // 60:.0f}m {rt % 60:.0f}s")
