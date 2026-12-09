"""
Copyright 2026 Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

Port of the SpatialData-export step of the iss-nf in-situ-sequencing
pipeline (https://github.com/BioImageTools/iss-nf, MIT license).

Writes the decoded spots and the registered/normalized images of an ISS
experiment to a SpatialData (https://spatialdata.scverse.org) zarr store,
packaged as a single zipped archive.

"""

import argparse
import os
import shutil
import tempfile
import zipfile

import numpy as np
import spatialdata as sd
import tifffile
from spatialdata.models import Image2DModel, PointsModel
from spatialdata.transformations import Identity, set_transformation


def read_table(path):
    """Read a comma- or tab-separated table (Galaxy converts CSV inputs to tabular)."""
    with open(path) as fh:
        first_line = fh.readline()
    delimiter = '\t' if '\t' in first_line else ','
    import pandas as pd
    return pd.read_csv(path, sep=delimiter)


def add_points(sdata, spots, key):
    """Add a (pre-filtered) decoded-spots table as a PointsModel element."""
    spots_filtered = spots.reset_index(drop=True)
    points = PointsModel.parse(
        spots_filtered,
        coordinates={'x': 'xc', 'y': 'yc'},
        feature_key='target_postcode' if 'target_postcode' in spots.columns else 'target',
        transformations={'global': Identity()},
    )
    sdata[key] = points


def filter_spots(spots, prob_threshold, target=None):
    """Select the spots that passed the (PoSTcode) decoding thresholds."""
    postcode = 'passes_thresholds_postcode' in spots.columns
    passes_col = 'passes_thresholds_postcode' if postcode else 'passes_thresholds'
    target_col = 'target_postcode' if postcode else 'target'
    spots_filtered = spots[spots[passes_col] == True]  # noqa: E712
    if postcode:
        spots_filtered = spots_filtered[spots_filtered['Probability'] > prob_threshold]
    if target is not None:
        spots_filtered = spots_filtered[spots_filtered[target_col] == target]
    return spots_filtered


def add_image(sdata, image_path, key):
    """Add a 2D image (y, x) as an Image2DModel element."""
    image = tifffile.imread(image_path)
    arr = np.expand_dims(np.asarray(image), axis=0)
    sd_image = Image2DModel.parse(arr, dims=('c', 'y', 'x'), chunks=(1, 2048, 2048))
    set_transformation(sd_image, Identity(), to_coordinate_system='global')
    sdata.images[key] = sd_image


def write_spatialdata(metadata_path, spots_table, nuclei_image, registered_images,
                      prob_threshold, output_zip):
    import json
    with open(metadata_path) as fh:
        metadata = json.load(fh)
    desired_genes = metadata.get('desired_genes') or []

    spots = read_table(spots_table)

    with tempfile.TemporaryDirectory() as tmp_dir:
        sdata = sd.SpatialData()

        add_points(sdata, filter_spots(spots, prob_threshold), 'transcripts')
        add_image(sdata, nuclei_image, 'org_dapi_img')
        for image_path in registered_images:
            base = os.path.splitext(os.path.basename(image_path))[0]
            # the round label is taken from the file name / collection element
            # identifier (e.g., 'r0' or 'registered_0_DAPI')
            add_image(sdata, image_path, f'reg_dapi_{base}_img')

        for gene_name in desired_genes:
            gene_spots = filter_spots(spots, prob_threshold, target=gene_name)
            if len(gene_spots):
                add_points(sdata, gene_spots, gene_name)

        store_dir = os.path.join(tmp_dir, 'spatialdata_processed')
        sdata.write(store_dir, overwrite=True, consolidate_metadata=True)

        # package the zarr store as a single zip archive, with the store
        # nested under a single top-level directory (as expected by the
        # Galaxy spatialdata.zip datatype)
        tmp_zip = store_dir + '.zip'
        store_name = os.path.basename(store_dir)
        with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(store_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.join(store_name, os.path.relpath(file_path, store_dir))
                    zf.write(file_path, arcname)
        shutil.move(tmp_zip, output_zip)


def main():
    parser = argparse.ArgumentParser(
        description="Write ISS decoding results to a SpatialData zarr store")
    parser.add_argument("spots_table", help="Path to the decoded spot table (CSV)")
    parser.add_argument("nuclei_image", help="Path to the normalized nuclei image (tiff)")
    parser.add_argument("registered_images", nargs='*',
                        help="Path(s) to the registered DAPI images (registered_<round>_DAPI.tiff)")
    parser.add_argument("metadata", help="Path to the experiment metadata (JSON)")
    parser.add_argument("output", help="Path to the SpatialData archive (.spatialdata.zip)")
    parser.add_argument("--prob_threshold", type=float, default=0.7,
                        help="Spots with a PoSTcode probability at or below this threshold are not included")
    args = parser.parse_args()

    write_spatialdata(args.metadata, args.spots_table, args.nuclei_image,
                      args.registered_images, args.prob_threshold, args.output)


if __name__ == "__main__":
    main()
