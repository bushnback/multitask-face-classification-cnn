"""
Sort the SCUT-FBP5500 photos into ethnicity and gender folders.

WHY THIS IS NEEDED
SCUT-FBP5500 is uneven: it has 4,000 Asian faces but only 1,500 Caucasian faces, so a network
trained on it may work better for some groups than for others. With the photos sorted by group,
you can test the network on each group separately and compare the results.

This script is optional. Neither the pipeline nor the training uses it. It only works with
SCUT-FBP5500, because it relies on the codes at the start of that dataset's file names:
    AF = Asian female, AM = Asian male, CF = Caucasian female, CM = Caucasian male

HOW TO USE IT
Put the SCUT-FBP5500 photos in this folder (subfolders are fine) and run, from the project folder:
    python 1_input_images/scut_fbp5500/PUT_SCUT_PHOTOS_HERE/sort_scut_by_ethnicity_and_gender.py

The photos are copied to 1_input_images/scut_fbp5500/by_ethnicity_and_gender. The originals are
never changed.
"""
import argparse
import filecmp
import re
import shutil
from collections import Counter
from pathlib import Path

DEFAULT_ARCHIVE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DEFAULT_ARCHIVE.parent / 'by_ethnicity_and_gender'

FOLDERS = {
    'AF': 'Asian_female',
    'AM': 'Asian_male',
    'CF': 'Caucasian_female',
    'CM': 'Caucasian_male',
}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
NAME_PATTERN = re.compile(r'(AF|AM|CF|CM)\d+', re.IGNORECASE)  # e.g. AF10


def sort_images(archive_dir, output_dir):
    """Copy every image in archive_dir (including subfolders) into its ethnicity and gender folder."""
    images = sorted(p for p in archive_dir.rglob('*')
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    for folder in FOLDERS.values():
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    copied, already_there = Counter(), 0
    unrecognised, conflicts = [], []

    for image in images:
        match = NAME_PATTERN.fullmatch(image.stem)
        if match is None:
            unrecognised.append(image)
            continue

        folder = FOLDERS[match.group(1).upper()]
        destination = output_dir / folder / image.name
        if not destination.exists():
            shutil.copy2(image, destination)
            copied[folder] += 1
        elif filecmp.cmp(image, destination, shallow=False):
            already_there += 1
        else:
            conflicts.append(image)  # Same name, different photo: never overwrite

    print(f"Found {len(images)} images in {archive_dir}")
    for folder in FOLDERS.values():
        print(f"  {folder}: {copied[folder]} copied")
    print(f"Already in place: {already_there}")
    for label, paths in (('Skipped, name not recognised', unrecognised),
                         ('Skipped, a different image with this name already exists', conflicts)):
        print(f"{label}: {len(paths)}")
        for path in paths[:10]:
            print(f"  {path}")
        if len(paths) > 10:
            print(f"  ... and {len(paths) - 10} more")
    print(f"Results are in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Sort SCUT-FBP5500 images by ethnicity and gender")
    parser.add_argument('archive', nargs='?', type=Path, default=DEFAULT_ARCHIVE,
                        help=f"Downloaded archive folder (default: {DEFAULT_ARCHIVE})")
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help=f"Where to put the sorted images (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()

    if not args.archive.is_dir():
        parser.error(f"Archive folder not found: {args.archive}")
    sort_images(args.archive.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
