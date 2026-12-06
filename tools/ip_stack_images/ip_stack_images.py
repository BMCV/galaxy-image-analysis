#!/usr/bin/env python
## Written by Kresimir Bestak and Florian Wuennemann and released under the MIT license

## Import packages
import argparse
import os

from PIL import Image, ImageDraw, ImageFont


def stack_images(input_paths, output_path, label=True, orientation="vertical"):
    ## Stack the given images vertically or horizontally into one composite PNG,
    ## optionally drawing each image's file name above/left of it
    print(input_paths)
    images = []
    for file_path in input_paths:
        img = Image.open(file_path)
        if label:
            image_name = os.path.basename(file_path).replace(".ome", "").replace(".crop", "_crop")
            draw = ImageDraw.Draw(img)
            font_size = 50
            font = ImageFont.load_default(font_size)
            draw.text((100, 50), image_name, fill="black", font=font)
        images.append(img)

    if orientation == "horizontal":
        combined_image = Image.new("RGB", (sum(img.size[0] for img in images), max(img.size[1] for img in images)))
        offset = 0
        for img in images:
            combined_image.paste(img, (offset, 0))
            offset += img.size[0]
    else:
        combined_image = Image.new("RGB", (max(img.size[0] for img in images), sum(img.size[1] for img in images)))
        offset = 0
        for img in images:
            combined_image.paste(img, (0, offset))
            offset += img.size[1]
    # Save as PNG explicitly: Galaxy passes an extensionless .dat output path,
    # so the format cannot be inferred from the file name
    combined_image.save(output_path, format="PNG")


## Run the script
if __name__ == "__main__":
    # Add an argument parser with options for the input images, the output image,
    # the label drawing and the stacking orientation
    parser = argparse.ArgumentParser()
    parser.add_argument("input_paths", nargs="+", help="Image paths to stack.")
    parser.add_argument("-o", "--output", help="Output image path (PNG).")
    parser.add_argument("--label", action="store_true", help="Draw the file name above each image.")
    parser.add_argument("--orientation", choices=["vertical", "horizontal"], default="vertical", help="Stacking orientation.")
    parser.add_argument("--version", action="version", version="0.1.0")
    args = parser.parse_args()

    stack_images(args.input_paths, args.output, label=args.label, orientation=args.orientation)
