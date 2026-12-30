# Prediction of Attractiveness using fine-tuned EfficientNet CNN

Can a neural network learn to classify a photo of a face as attractive or not attractive, and does that still work on photos from a completely different dataset?

This course project fine-tunes a multi-task convolutional neural network to predict gender and attractiveness. It uses EfficientNet, pretrained on ImageNet, and the labelled [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) dataset. The trained network then sorts photos from CelebA, a dataset it has never seen. It was very accurate at classifying gender but struggled more with attractiveness.

## Getting started

The trained neural network is included, so there is no need to train anything. The photos are not included, because the datasets do not belong to this project.

### 1. Install

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 and PyTorch 2.6. PyTorch 1.13 or newer is required. It runs on any computer, but is much faster on an NVIDIA GPU; see [pytorch.org](https://pytorch.org/get-started/locally/) for the GPU version.

### 2. Put the photos here

Download [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) ("Align&Cropped Images" and `list_attr_celeba.txt`), unzip it, and put it in:

```
1_input_images/celeba/PUT_CELEBA_PHOTOS_HERE/
```

Subfolders are fine, and file names must stay as they are. You can use only some of the photos for a quicker run.

The photos are also on [Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset), but the labels there are a `.csv` file, which the scripts do not read. For the comparison with CelebA's own labels, get `list_attr_celeba.txt` from the official page.

### 3. Run it

```bash
python run_pipeline.py
```

The sorted photos end up in `4_output_images/celeba/`, and the script prints how often the network agrees with CelebA's own labels. Empty that folder before running again, so old and new results do not mix.

### Optional: train a new network

1. Download [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release), including `All_labels.txt`, and put it in `1_input_images/scut_fbp5500/PUT_SCUT_PHOTOS_HERE/`.
2. Run `python run_pipeline.py --train`. The longest training run in this project took 45 minutes on an NVIDIA RTX 4070.

This runs all four steps and sorts the CelebA photos with the new network. Sorting and splitting the SCUT photos are skipped if they are already done.

You can also run the steps one at a time from the project folder:

```bash
python src/step1_prepare_images.py
python src/step2_split_data.py
python src/step3_train_model.py
python src/step4_classify_images.py
```

When run on its own, step 3 opens chart windows. Close each one to let it continue. Step 4 uses the included network unless you add `--model path/to/network.pth`.

## Results

### On SCUT-FBP5500 validation photos

| | Accuracy |
|---|---|
| Gender | 98.9% |
| Attractiveness | 92.2% |

The network was trained for 65 epochs: 50 with the EfficientNet backbone frozen, then 15 of fine-tuning. It uses EfficientNet-B0, the smallest version. The larger B2 was also tried, but B0 gave better attractiveness accuracy.

These are the scores recorded during training. Image resizing has changed slightly since then, so the current code gives 98.4% and 92.0%.

![Attractiveness accuracy per epoch](3_trained_models/training_history/facial_classifier_efficientnet_b0_20250325_234208/attr_accuracy.png)
![Gender accuracy per epoch](3_trained_models/training_history/facial_classifier_efficientnet_b0_20250325_234208/gender_accuracy.png)

- Gender was much easier to learn: by the second epoch it reached 93%, compared with 86% for attractiveness.
- Accuracy jumped at epoch 50, when the EfficientNet backbone was unlocked for fine-tuning.
- Validation scores are mostly higher than training scores because dropout and data augmentation only apply during training.

### On CelebA, a dataset the network has never seen

The network sorted 10,000 CelebA photos. It was less than 70% confident about 31% of them, and those were set aside as unsure. For the rest, the course report found:

| | Result |
|---|---|
| Women recognised as women | 97% |
| Men recognised as men | 94% |
| Attractiveness | Worked well for women, less well for men |

Attractiveness was judged by eye, which is subjective, because CelebA's attractiveness labels were not considered accurate enough to rely on. For comparison, the network agrees with those labels 65% of the time (76% for women, 48% for men).

The network did worse on faces that were turned away or partly covered by hats or sunglasses, because every training photo shows an uncovered face from the front.

## Limitations and ethics

- **Attractiveness is subjective.** It is personal and culturally influenced. The network learned the average opinion of 60 volunteers, not an objective truth.
- **The training data is biased.** The raters were predominantly Asian, and the photos show only Asian (4,000) and Caucasian (1,500) faces.
- **The training set is small**, with only 5,500 photos.
- **Gender is treated as binary**, because that is how both datasets are labelled.
- **Not shown:** whether taking gender into account improves attractiveness predictions.

The aim is to explore what a neural network can do with a subjective and potentially biased topic, not to judge or discriminate against people. It should not be used to make decisions about anyone.

### Ideas for improvement

- Train on a larger and more diverse dataset.
- Feed the gender prediction directly into the attractiveness classifier, and test whether that improves the results.
- Train with partly covered faces and different angles.

## Pipeline

The numbered folders hold the data at each stage, and the numbered scripts in `src/` do the work between them. By default, `run_pipeline.py` runs only step 4, with the network that is already trained. Adding `--train` runs all four.

```
1_input_images  ──►  2_train_val_split  ──►  3_trained_models  ──►  4_output_images
labelled faces       80% train, 20% val      model + history        faces sorted by
and new faces                                                       predicted class
```

| Step | What it does | Reads | Writes |
|---|---|---|---|
| 1. `step1_prepare_images.py` | Sorts the SCUT photos by gender and attractiveness | `PUT_SCUT_PHOTOS_HERE/` | `1_input_images/scut_fbp5500/male/` and `female/` |
| 2. `step2_split_data.py` | Splits them into training and validation photos | `male/` and `female/` | `2_train_val_split/scut_fbp5500/` |
| 3. `step3_train_model.py` | Trains the neural network | `2_train_val_split/scut_fbp5500/` | `3_trained_models/` |
| 4. `step4_classify_images.py` | Sorts new faces with the trained network | `PUT_CELEBA_PHOTOS_HERE/` | `4_output_images/celeba/` |

Step 1 turns the average scores from 1 to 5 into two classes: each score is doubled and rounded down, and 6 or higher counts as attractive.

In step 4, faces the model is less than 70% sure about go into `low_confidence/` and are left out of that comparison. Output file names include the confidence: `000001_g0.99_a0.99.png` means 99% for gender and 99% for attractiveness.

## Project Structure

```
├── run_pipeline.py                      # START HERE: sorts new faces, or runs all four steps with --train
├── 1_input_images/                      # All input images
│   ├── scut_fbp5500/
│   │   ├── PUT_SCUT_PHOTOS_HERE/        # <- SCUT-FBP5500 download goes here (only for training)
│   │   │   └── sort_scut_by_ethnicity_and_gender.py   # Optional: groups the photos to compare results
│   │   └── male/, female/               # Created by step 1
│   └── celeba/
│       └── PUT_CELEBA_PHOTOS_HERE/      # <- CelebA download goes here
├── 2_train_val_split/                   # Created by step 2
├── 3_trained_models/
│   ├── attractiveness_b0_final.pth      # The trained neural network, ready to use
│   └── training_history/                # Metrics and charts, one folder per run
├── 4_output_images/                     # RESULTS: new faces sorted by prediction, created by step 4
├── src/
│   ├── step1_prepare_images.py
│   ├── step2_split_data.py
│   ├── step3_train_model.py
│   ├── step4_classify_images.py
│   ├── reset_script.py                  # Extra: deletes the split and archives newly trained networks
│   └── modules/
│       ├── model.py                     # The neural network architecture and loss function
│       ├── dataset.py                   # Image loading and augmentation
│       └── train.py                     # Training, evaluation and plotting functions
├── LICENSE
├── README.md
└── requirements.txt
```

## Training

The project comes with a trained network. To train a new one, run:

```bash
python run_pipeline.py --train
```

The training script, `src/step3_train_model.py`, uses hardcoded parameters instead of command-line arguments, making it easier to run directly from VS Code or similar IDEs.

### Training Features

- **Enhanced Data Augmentation**: Includes random flips, small rotations and shifts, color changes, and random erasing
- **Transfer Learning**: Uses a pretrained EfficientNet backbone with frozen weights initially, then fine-tunes
- **Early Stopping**: Prevents overfitting by monitoring validation loss
- **Regularization**: Increased dropout and weight decay to improve generalization
- **Training History**: Saves detailed training history with timestamped directories

### Training Parameters

The main training parameters are now hardcoded in `src/step3_train_model.py`:

- EfficientNet version: b0 (smaller model to reduce overfitting)
- Batch size: 32
- Max epochs: 50 with the backbone frozen, then 15 of fine-tuning (with early stopping), as used for the included network
- Learning rate: 0.0005 (reduced to prevent overfitting)
- Weight decay: 5e-4 (increased for regularization)
- Task weights: Gender (1.0), Attractiveness (1.5)
- Frozen backbone: True (with unfreezing for fine-tuning)

## Model Architecture

```
        Input image (260 x 260)
                  │
   EfficientNet-B0, pretrained on ImageNet
                  │  1280 features
        Shared feature extractor
   Dropout 0.4 → Linear 1280 → 512 → ReLU
        → BatchNorm → Dropout 0.4
                  │
        ┌─────────┴─────────┐
 Gender classifier   Attractiveness classifier
  (Linear 512 → 2)      (Linear 512 → 2)
```

**Why predict gender too?** The idea behind the project is that what makes a face attractive may differ between women and men. One network therefore learns both tasks from the same shared features, so what it learns about gender can also inform attractiveness. The influence is indirect: the attractiveness classifier does not receive the gender prediction itself.

The loss function is a weighted combination of the task-specific losses:

```
total_loss = gender_weight * gender_loss + attr_weight * attr_loss
```

## Anti-Overfitting Strategies

This implementation uses several strategies to combat overfitting:

1. **Enhanced Data Augmentation**: Multiple transformations to artificially increase dataset size
2. **Early Stopping**: Monitoring validation loss to prevent overtraining
3. **Transfer Learning**: Two-phase approach with frozen backbone initially
4. **Regularization**: Higher dropout rates and weight decay
5. **Smaller Model**: Using EfficientNet-b0 instead of larger variants
6. **Task Weighting**: Prioritizing the more difficult attractiveness task

## Training History and Visualization

After training, results are saved in:

- `./3_trained_models/`: Contains the saved model checkpoints
- `./3_trained_models/training_history/`: Contains timestamped directories with:
  - Training and validation metrics in JSON format
  - Loss curves
  - Accuracy curves for each task
  - Confusion matrices

## Extending the Model

To extend the model with additional tasks or features:

1. Add new task-specific heads to the `FacialClassifier` class in `src/modules/model.py`
2. Update the `MultitaskLoss` class to include the new task
3. Modify the dataset class to include labels for the new task
4. Update the training and evaluation functions to handle the new task

## Dataset terms

Both datasets are for non-commercial research only, so the trained network should be used that way too. CelebA does not allow its photos to be redistributed. If you use these datasets, please cite SCUT-FBP5500 (Liang et al., ICPR 2018) and CelebA (Liu et al., ICCV 2015).

## License

The code is available under the [MIT License](LICENSE). The datasets are not covered by it.
