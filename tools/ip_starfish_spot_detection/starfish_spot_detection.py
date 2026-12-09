"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the spot-detection/decoding steps of the iss-nf in-situ-sequencing
pipeline (https://github.com/BioImageTools/iss-nf, MIT license).

Detects spots in tiled primary images and decodes them against a codebook
using starfish (https://github.com/spacetx/starfish).

"""

import argparse
import csv
import os
import shutil
import tempfile

import numpy as np
from slicedimage import ImageFormat
from starfish import Experiment
from starfish.core.spots.DecodeSpots.trace_builders import build_spot_traces_exact_match
from starfish.core.types import Axes
from starfish.experiment.builder import format_structured_dataset
from starfish.image import ApplyTransform, Filter, LearnTransform
from starfish.spots import DecodeSpots, FindSpots
from starfish.core.experiment.experiment import FieldOfView


def join_coordinates(coordinates_files, output_csv):
    """Concatenate coordinates tables into a single CSV with one header row.

    The input tables may be comma- or tab-separated (Galaxy converts CSV
    inputs to the tabular format, i.e., tab-separated, when staging them).
    """
    columns = ['fov', 'round', 'ch', 'zplane',
               'xc_min', 'yc_min', 'zc_min', 'xc_max', 'yc_max', 'zc_max']
    with open(output_csv, 'w', newline='') as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=columns)
        writer.writeheader()
        for coordinates_file in coordinates_files:
            with open(coordinates_file) as in_fh:
                first_line = in_fh.readline()
                in_fh.seek(0)
                delimiter = '\t' if '\t' in first_line else ','
                for row in csv.DictReader(in_fh, delimiter=delimiter):
                    writer.writerow({column: row[column] for column in columns})


def build_experiment(tile_dir, coordinates_files, codebook_path, output_dir):
    """Assemble a starfish experiment (SpaceTx format) from tiled images and coordinates.

    `format_structured_dataset` infers the stack structure from the tile file
    names ({img_type}-f{fov}-r{round}-c{ch}-z{z}.tiff). It is called once per
    image type because tiles of different image types share the same
    (fov, round, ch, zplane) identifiers; the per-type tilesets are then
    merged into a single experiment.json (as in the iss-nf pipeline).
    """
    import json

    os.makedirs(output_dir, exist_ok=True)
    joined_coordinates = os.path.join(output_dir, "coordinates.csv")
    join_coordinates(coordinates_files, joined_coordinates)

    tile_names = sorted(os.listdir(tile_dir))
    image_types = sorted({name.split("-")[0] for name in tile_names if "-" in name})

    experiment = {
        "version": "5.0.0",
        "images": {},
        "extras": {},
        "codebook": "codebook.json",
    }
    for image_type in image_types:
        type_dir = os.path.join(output_dir, image_type)
        os.makedirs(type_dir, exist_ok=True)
        for name in tile_names:
            if name.startswith(image_type + "-"):
                shutil.copy(os.path.join(tile_dir, name), os.path.join(type_dir, name))
        format_structured_dataset(type_dir, joined_coordinates, type_dir, ImageFormat.TIFF, in_place=True)
        # format_structured_dataset writes the tileset (<image_type>.json), the
        # per-FOV tilesets (<image_type>-fov_XXX.json), and the tiles into
        # type_dir, all referencing each other by relative paths. Move
        # everything into the flat output directory so the references resolve.
        for name in os.listdir(type_dir):
            if name in ("experiment.json", "codebook.json"):
                continue
            shutil.move(os.path.join(type_dir, name), os.path.join(output_dir, name))
        shutil.rmtree(type_dir)
        experiment["images"][image_type] = f"{image_type}.json"

    shutil.copy(codebook_path, os.path.join(output_dir, "codebook.json"))
    experiment_json = os.path.join(output_dir, "experiment.json")
    with open(experiment_json, "w") as fh:
        json.dump(experiment, fh, indent=4)
    return experiment_json


def pick_calibration_tiles(experiment_json, n_tiles):
    """Deterministically pick the n tiles whose anchor_dots images have the highest total intensity."""
    experiment = Experiment.from_json(experiment_json)
    intensities = []
    for fov_name in experiment.keys():
        image = experiment[fov_name].get_image("anchor_dots")
        intensities.append((fov_name, float(image.xarray.sum())))
    ranked = sorted(intensities, key=lambda x: x[1], reverse=True)
    return [fov_name for fov_name, _ in ranked[:n_tiles]]


def process_fov(experiment_json, fov_name, threshold, filter_radius, min_sigma, max_sigma, num_sigma, output_dir, local_registration=True):
    """Register, filter, detect, and decode spots for one field of view."""
    experiment = Experiment.from_json(experiment_json)
    fov = experiment[fov_name]
    primary = fov.get_image(FieldOfView.PRIMARY_IMAGES)
    reference = fov.get_image("anchor_dots")

    if local_registration:
        learn_translation = LearnTransform.Translation(reference_stack=reference, axes=Axes.ROUND, upsampling=100)
        transforms_list = learn_translation.run(primary.reduce({Axes.CH, Axes.ZPLANE}, func='max'))
        warp = ApplyTransform.Warp()
        primary = warp.run(primary, transforms_list=transforms_list, in_place=False, verbose=False)

    filt = Filter.WhiteTophat(masking_radius=filter_radius)
    primary = filt.run(primary, verbose=False, in_place=False)
    reference = filt.run(reference, verbose=False, in_place=False)

    blob_detector = FindSpots.BlobDetector(
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold=threshold,
        is_volume=False,
        measurement_type='mean')
    dots_max = reference.reduce((Axes.ROUND, Axes.ZPLANE), func='max')
    spots = blob_detector.run(image_stack=primary, reference_image=dots_max)

    decoder = DecodeSpots.PerRoundMaxChannel(codebook=experiment.codebook)
    decoded = decoder.run(spots=spots)

    spot_traces = build_spot_traces_exact_match(spots)
    np.save(os.path.join(output_dir, f"{fov_name}.npy"), spot_traces)
    decoded.to_features_dataframe().to_csv(
        os.path.join(output_dir, f"{fov_name}-starfish_results-{threshold}.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description="Detect and decode spots in tiled ISS images using starfish")
    parser.add_argument("input_dir", help="Directory containing the tiled images ({img_type}-f{fov}-r{r}-c{c}-z0.tiff)")
    parser.add_argument("coordinates", nargs="+", help="Path(s) to the coordinates table(s) (fov,round,ch,zplane,xc_min,...)")
    parser.add_argument("codebook", help="Path to the SpaceTx codebook (JSON)")
    parser.add_argument("output_dir", help="Directory for the decoded results")
    parser.add_argument("--thresholds", nargs="+", type=float, required=True,
                        help="Spot-detection threshold(s); for each threshold and field of view, results are written separately")
    parser.add_argument("--fov_names", nargs="*", default=None,
                        help="Field(s) of view to process (default: all fields of view of the experiment)")
    parser.add_argument("--n_calibration_tiles", type=int, default=None,
                        help="If set, only the n tiles with the highest anchor_dots intensity are processed (threshold sweep)")
    parser.add_argument("--filter_radius", type=int, default=5, help="Radius of the white top-hat filter (pixels)")
    parser.add_argument("--min_sigma", type=float, default=1, help="Minimum sigma of the blob detector")
    parser.add_argument("--max_sigma", type=float, default=3, help="Maximum sigma of the blob detector")
    parser.add_argument("--num_sigma", type=int, default=30, help="Number of sigma values between min and max sigma")
    parser.add_argument("--no_local_registration", action="store_true", default=False,
                        help="Skip the per-round local translation registration")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp_dir:
        experiment_json = build_experiment(args.input_dir, args.coordinates, args.codebook, tmp_dir)

        if args.fov_names:
            fov_names = args.fov_names
        elif args.n_calibration_tiles is not None:
            fov_names = pick_calibration_tiles(experiment_json, args.n_calibration_tiles)
        else:
            experiment = Experiment.from_json(experiment_json)
            fov_names = list(experiment.keys())

        os.makedirs(args.output_dir, exist_ok=True)
        for fov_name in fov_names:
            for threshold in args.thresholds:
                process_fov(
                    experiment_json, fov_name, threshold,
                    args.filter_radius, args.min_sigma, args.max_sigma, args.num_sigma,
                    args.output_dir,
                    local_registration=not args.no_local_registration)


if __name__ == "__main__":
    main()
