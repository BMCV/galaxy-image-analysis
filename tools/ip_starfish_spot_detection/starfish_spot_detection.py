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
import re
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


SPACE_TX_NAME_RE = re.compile(
    r'(?P<img_type>.+)-f(?P<fov>\d+)-r(?P<round>\d+)-c(?P<ch>\d+)-z(?P<zplane>\d+)\.(?P<ext>.+)')


def read_table_rows(path):
    """Read a comma- or tab-separated table (Galaxy converts CSV inputs to
    tabular, i.e., tab-separated, when staging them)."""
    with open(path) as fh:
        first_line = fh.readline()
    delimiter = '\t' if '\t' in first_line else ','
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def parse_space_tx_name(name):
    """Parse a tile name of the form {img_type}-f{fov}-r{round}-c{ch}-z{z}.{ext}."""
    match = SPACE_TX_NAME_RE.fullmatch(name)
    if not match:
        return None
    return {
        'img_type': match.group('img_type'),
        'fov': int(match.group('fov')),
        'round': int(match.group('round')),
        'ch': int(match.group('ch')),
        'zplane': int(match.group('zplane')),
    }


def parse_source_identifier(identifier):
    """Parse the image type (and, for primary images, the round and channel)
    from a coordinates-table element identifier.

    Supported conventions (image type, optionally interleaved with round/channel
    tokens): `primary`, `primary-r1-c0`, `r1-primary-c0`, `anchor_dots`,
    `anchor_nuclei`, ...
    """
    stem = os.path.splitext(identifier)[0]
    # anchor image types contain an underscore themselves
    if 'anchor_dots' in stem:
        return 'anchor_dots', None, None
    if 'anchor_nuclei' in stem:
        return 'anchor_nuclei', None, None
    tokens = re.split(r'[-_]', stem)
    img_type = None
    round_ = ch = None
    for token in tokens:
        match = re.fullmatch(r'r(\d+)', token)
        if match:
            round_ = int(match.group(1))
            continue
        match = re.fullmatch(r'c(\d+)', token)
        if match:
            ch = int(match.group(1))
            continue
        if img_type is None:
            img_type = token
    return img_type, round_, ch


def collect_tile_entries(tile_dir, coordinates_files):
    """Collect the tiles of the experiment with their SpaceTx names and
    physical coordinates.

    Two naming conventions are supported for the tiles (and matching
    coordinates tables, which Galaxy preserves as element identifiers):

    1. Standalone: tiles are named {img_type}-f{fov}-r{round}-c{ch}-z{z}.tiff
       and the coordinates tables contain fov, round, ch, zplane, xc_min,
       yc_min, zc_min, xc_max, yc_max, zc_max columns.
    2. Workflow: the tiles of each source image are a flattened collection
       (element identifiers {image_identifier}-{tile_id}, e.g.
       primary-r1-c0-3.tiff) and the coordinates tables are the coordinate
       outputs of the tiling step (tile_id, y_min, x_min, y_max, x_max),
       identified by the source image identifier (e.g. primary-r1-c0; the
       image type, and for primary images the round and channel, are parsed
       from this identifier).
    """
    tile_names = sorted(
        name for name in os.listdir(tile_dir) if not name.startswith('.'))
    coordinates_sources = []
    for coordinates_file in coordinates_files:
        base = os.path.basename(coordinates_file)
        identifier = os.path.splitext(base)[0]
        coordinates_sources.append((identifier, base, coordinates_file))
    # longest identifiers first so that prefix matching is unambiguous
    coordinates_sources.sort(key=lambda item: len(item[0]), reverse=True)

    entries = []
    matched_tiles = set()
    for identifier, source_name, coordinates_file in coordinates_sources:
        rows = read_table_rows(coordinates_file)
        if not rows:
            continue
        first_row = rows[0]
        if 'round' in first_row and 'fov' in first_row:
            # standalone convention: full SpaceTx coordinates; the tiles are
            # named {img_type}-f{fov}-r{round}-c{ch}-z{z}.tiff. Tiles of
            # different image types share (fov, round, ch, zplane) keys; a
            # coordinates row then applies to all of them.
            tiles_by_key = {}
            for name in tile_names:
                parsed = parse_space_tx_name(name)
                if parsed:
                    key = (parsed['fov'], parsed['round'], parsed['ch'], parsed['zplane'])
                    tiles_by_key.setdefault(key, []).append((parsed['img_type'], name))
                    matched_tiles.add(name)
            for row in rows:
                key = (int(row['fov']), int(row['round']), int(row['ch']), int(row['zplane']))
                if key not in tiles_by_key:
                    raise ValueError(
                        f"No tile found for the coordinates row fov={row['fov']}, "
                        f"round={row['round']}, ch={row['ch']}, zplane={row['zplane']}")
                for img_type, tile_name in tiles_by_key[key]:
                    entries.append({
                        'name': tile_name,
                        'img_type': img_type,
                        'fov': key[0],
                        'round': key[1],
                        'ch': key[2],
                        'zplane': key[3],
                        'xc_min': float(row['xc_min']),
                        'yc_min': float(row['yc_min']),
                        'zc_min': float(row['zc_min']),
                        'xc_max': float(row['xc_max']),
                        'yc_max': float(row['yc_max']),
                        'zc_max': float(row['zc_max']),
                        'tile_path': os.path.join(tile_dir, tile_name),
                    })
            continue

        # workflow convention: tiles of this source image are prefixed with
        # the source image identifier
        img_type, round_, ch = parse_source_identifier(identifier)
        source_tiles = []
        for name in tile_names:
            if name in matched_tiles:
                continue
            prefixes = [identifier + '-', identifier + '_']
            if '.' in source_name:
                # tiles produced from a dataset whose name includes the file
                # extension carry it in their prefix (e.g. 'r0-c0.tiff-3')
                prefixes += [source_name + '-', source_name + '_']
            matching = [prefix for prefix in prefixes if name.startswith(prefix)]
            if matching:
                trailing = name[len(matching[0]):]
                fov = int(os.path.splitext(trailing)[0])
                source_tiles.append((fov, name))
                matched_tiles.add(name)
        if not source_tiles:
            raise ValueError(
                f"No tiles found for the coordinates table '{identifier}'")
        source_tiles.sort()
        for fov, name in source_tiles:
            row = next(row for row in rows if int(row['tile_id']) == fov)
            if img_type == 'primary':
                if round_ is None or ch is None:
                    raise ValueError(
                        "The element identifier of a primary-image coordinates "
                        f"table must encode the round and channel ('primary-r{round_}-c{ch}'), "
                        f"got '{identifier}'")
                tile_round, tile_ch = round_, ch
            else:
                tile_round, tile_ch = 0, 0
            entries.append({
                'name': f"{img_type}-f{fov}-r{tile_round}-c{tile_ch}-z0.tiff",
                'img_type': img_type,
                'fov': fov,
                'round': tile_round,
                'ch': tile_ch,
                'zplane': 0,
                'xc_min': float(row['x_min']),
                'yc_min': float(row['y_min']),
                'zc_min': 0.0,
                'xc_max': float(row['x_max']),
                'yc_max': float(row['y_max']),
                'zc_max': 0.0001,
                'tile_path': os.path.join(tile_dir, name),
            })

    unmatched = [name for name in tile_names if name not in matched_tiles]
    if unmatched:
        raise ValueError(
            "No coordinates table found for the tile(s): " + ', '.join(unmatched))
    return entries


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
    entries = collect_tile_entries(tile_dir, coordinates_files)

    joined_coordinates = os.path.join(output_dir, "coordinates.csv")
    columns = ['fov', 'round', 'ch', 'zplane',
               'xc_min', 'yc_min', 'zc_min', 'xc_max', 'yc_max', 'zc_max']
    with open(joined_coordinates, 'w', newline='') as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=columns)
        writer.writeheader()
        for entry in entries:
            writer.writerow({column: entry[column] for column in columns})

    image_types = sorted({entry['img_type'] for entry in entries})

    experiment = {
        "version": "5.0.0",
        "images": {},
        "extras": {},
        "codebook": "codebook.json",
    }
    for image_type in image_types:
        type_dir = os.path.join(output_dir, image_type)
        os.makedirs(type_dir, exist_ok=True)
        for entry in entries:
            if entry['img_type'] != image_type:
                continue
            shutil.copy(entry['tile_path'], os.path.join(type_dir, entry['name']))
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
    parser.add_argument("--thresholds", nargs="+", type=float, default=None,
                        help="Spot-detection threshold(s); for each threshold and field of view, results are written separately")
    parser.add_argument("--threshold_table", default=None,
                        help="Read the spot-detection threshold from this table (overrides --thresholds); the file content is expected to be a single number")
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

    if args.threshold_table is not None:
        with open(args.threshold_table) as fh:
            args.thresholds = [float(fh.read().strip().split()[0])]
    if not args.thresholds:
        parser.error('either a threshold (--thresholds) or a threshold table (--threshold_table) is required')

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
