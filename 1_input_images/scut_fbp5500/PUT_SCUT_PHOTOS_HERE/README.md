# Put the SCUT-FBP5500 photos here

**Only needed to train a new network.** To use the one that is included, leave this folder empty.

1. Download SCUT-FBP5500 from <https://github.com/HCIILAB/SCUT-FBP5500-Database-Release>.
2. Unzip it and put everything in this folder. Subfolders are fine.
3. Check that `All_labels.txt` is included. It comes with the download and holds the scores.
4. From the project folder, run `python run_pipeline.py --train`.

`sort_scut_by_ethnicity_and_gender.py` is optional. It groups the photos so you can check whether the network works equally well for everyone.

Photos in this folder are not uploaded to GitHub.
