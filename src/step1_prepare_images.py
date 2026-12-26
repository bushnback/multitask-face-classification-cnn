"""
Step 1: sort the downloaded SCUT-FBP5500 photos into the labelled folders used for training.

Put the SCUT-FBP5500 download in 1_input_images/scut_fbp5500/PUT_SCUT_PHOTOS_HERE and run:
    python src/step1_prepare_images.py

Gender comes from the second letter of each file name (AF10.jpg is female, AM10.jpg is male).
Attractiveness comes from the average score (1 to 5) in All_labels.txt: the score is doubled
and rounded down, and 6 or higher counts as attractive.

Photos are copied, so the download is never changed.
"""
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

SCUT_DIR = Path(__file__).resolve().parents[1] / '1_input_images' / 'scut_fbp5500'
DOWNLOAD_DIR = SCUT_DIR / 'PUT_SCUT_PHOTOS_HERE'
LABELS_NAME = 'All_labels.txt'
GENDERS = {'F': 'female', 'M': 'male'}
ATTRACTIVE_THRESHOLD = 6  # On the doubled 2 to 10 scale


def read_scores(labels_file):
    """Return a dictionary mapping image names to their average score."""
    scores = {}
    for line in labels_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            scores[parts[0]] = float(parts[1])
    return scores


def main():
    # The photos and labels can be in any subfolder of the download
    photos = {p.name: p for p in DOWNLOAD_DIR.rglob('*.jpg')}
    labels_file = next(DOWNLOAD_DIR.rglob(LABELS_NAME), None)
    if not photos:
        sys.exit(f"No photos found. Put the SCUT-FBP5500 download in:\n  {DOWNLOAD_DIR}")
    if labels_file is None:
        sys.exit(f"{LABELS_NAME} not found. It comes with the SCUT-FBP5500 download and belongs in:\n  {DOWNLOAD_DIR}")

    scores = read_scores(labels_file)
    counts, missing = Counter(), []
    for name, score in scores.items():
        if name not in photos:
            missing.append(name)
            continue
        doubled_score = math.floor(score * 2)
        gender = GENDERS[name[1]]
        attractiveness = 'attractive' if doubled_score >= ATTRACTIVE_THRESHOLD else 'not_attractive'

        destination = SCUT_DIR / gender / attractiveness / f"{doubled_score}_{name}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(photos[name], destination)
        counts[f"{gender}/{attractiveness}"] += 1

    print(f"Sorted {sum(counts.values())} photos into {SCUT_DIR}")
    for folder, count in sorted(counts.items()):
        print(f"  {folder}: {count}")
    if missing:
        print(f"Warning: {len(missing)} photos listed in {LABELS_NAME} were not found, e.g. {missing[0]}")


if __name__ == '__main__':
    main()
