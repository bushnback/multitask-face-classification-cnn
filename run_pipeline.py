"""
START HERE: sorts new photos by predicted gender and attractiveness.

    python run_pipeline.py           use the trained network included with the project
    python run_pipeline.py --train   train a new network first (optional)

Before the first run, put the CelebA photos in 1_input_images/celeba/PUT_CELEBA_PHOTOS_HERE.
Only --train needs the SCUT-FBP5500 photos, in 1_input_images/scut_fbp5500/PUT_SCUT_PHOTOS_HERE.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCUT_DIR = ROOT / '1_input_images' / 'scut_fbp5500'
SCUT_DOWNLOAD = SCUT_DIR / 'PUT_SCUT_PHOTOS_HERE'
CELEBA_DOWNLOAD = ROOT / '1_input_images' / 'celeba' / 'PUT_CELEBA_PHOTOS_HERE'
SPLIT_DIR = ROOT / '2_train_val_split' / 'scut_fbp5500'
MODELS_DIR = ROOT / '3_trained_models'
OUTPUT_DIR = ROOT / '4_output_images' / 'celeba'


def has_photos(folder):
    return any(p.suffix.lower() in ('.jpg', '.jpeg', '.png') for p in folder.rglob('*'))


def run_step(title, script, *arguments):
    print(f"\n=== {title} ===", flush=True)
    # Charts are saved to files, so do not open windows that pause the pipeline
    environment = {**os.environ, 'MPLBACKEND': 'Agg'}
    result = subprocess.run([sys.executable, str(ROOT / 'src' / script), *arguments], cwd=ROOT, env=environment)
    if result.returncode != 0:
        sys.exit(f"\nStopped: {title} did not finish. See the message above.")


def main():
    parser = argparse.ArgumentParser(description="Sort new photos with the trained network")
    parser.add_argument('--train', action='store_true',
                        help="run steps 1 to 3 first, to train a new network on the SCUT-FBP5500 photos")
    args = parser.parse_args()

    is_sorted = has_photos(SCUT_DIR / 'male') and has_photos(SCUT_DIR / 'female')
    is_split = has_photos(SPLIT_DIR / 'train') and has_photos(SPLIT_DIR / 'val')

    # Check everything first, so a problem shows up before the long training step
    problems = []
    if args.train:
        if not (is_sorted or is_split or has_photos(SCUT_DOWNLOAD)):
            problems.append(f"Put the SCUT-FBP5500 photos in {SCUT_DOWNLOAD}")
    elif not any(MODELS_DIR.glob('*.pth')):
        problems.append(f"There is no trained network in {MODELS_DIR}. Add --train to train one")
    if not has_photos(CELEBA_DOWNLOAD):
        problems.append(f"Put the CelebA photos in {CELEBA_DOWNLOAD}")
    if has_photos(OUTPUT_DIR):
        problems.append(f"Move or delete the results of the last run, so old and new do not mix: {OUTPUT_DIR}")
    if problems:
        sys.exit("Not ready to run yet:\n" + "\n".join(f"  - {p}" for p in problems))

    step4_arguments = []
    if args.train:
        if is_sorted or is_split:
            print("Step 1 skipped: the SCUT photos are already sorted")
        else:
            run_step("Step 1 of 4: sort the SCUT photos", 'step1_prepare_images.py')
        if is_split:
            print("Step 2 skipped: the training and validation split already exists")
        else:
            run_step("Step 2 of 4: split into training and validation", 'step2_split_data.py')
        run_step("Step 3 of 4: train the neural network", 'step3_train_model.py')
        new_network = max(MODELS_DIR.glob('*.pth'), key=lambda p: p.stat().st_mtime)
        step4_arguments = ['--model', str(new_network)]
    else:
        print("Using the trained network, so steps 1 to 3 are not needed")
    run_step("Step 4 of 4: sort the CelebA photos", 'step4_classify_images.py', *step4_arguments)
    print(f"\nDone. The sorted photos are in {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
