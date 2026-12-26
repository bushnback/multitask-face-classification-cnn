# Step 2: copy the labelled input images into train and validation sets
import os
import shutil
import random
import sys
from pathlib import Path

def create_val_split(data_dir, output_dir, val_ratio=0.2, seed=42):
    """
    Creates a validation split from the existing dataset.
    
    Args:
        data_dir: Base directory with male/female and attractive/not_attractive folders
        output_dir: Directory where the train and val folders are created
        val_ratio: Proportion of data to use for validation (default 0.2 = 20%)
        seed: Random seed for reproducibility
    """
    if not any(os.path.isdir(os.path.join(data_dir, gender)) for gender in ['male', 'female']):
        sys.exit(f"No sorted photos in {data_dir}. Run step 1 first: python src/step1_prepare_images.py")

    random.seed(seed)
    
    # Create validation directory structure
    val_dir = os.path.join(output_dir, 'val')
    train_dir = os.path.join(output_dir, 'train')
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)
    
    # Process each gender
    for gender in ['male', 'female']:
        # Create gender directories in train and val
        os.makedirs(os.path.join(train_dir, gender), exist_ok=True)
        os.makedirs(os.path.join(val_dir, gender), exist_ok=True)
        
        # Process each attractiveness category
        for attr in ['attractive', 'not_attractive']:
            # Create attractiveness directories in train and val
            os.makedirs(os.path.join(train_dir, gender, attr), exist_ok=True)
            os.makedirs(os.path.join(val_dir, gender, attr), exist_ok=True)
            
            # Get all images in the current category
            src_dir = os.path.join(data_dir, gender, attr)
            if not os.path.exists(src_dir):
                print(f"Warning: Directory {src_dir} does not exist")
                continue
                
            images = [f for f in os.listdir(src_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            # Randomly select validation images
            num_val = int(len(images) * val_ratio)
            val_images = random.sample(images, num_val)
            
            # Move images to appropriate directories
            for img in images:
                src_path = os.path.join(src_dir, img)
                if img in val_images:
                    # Move to validation set
                    dst_path = os.path.join(val_dir, gender, attr, img)
                else:
                    # Move to training set
                    dst_path = os.path.join(train_dir, gender, attr, img)
                
                shutil.copy(src_path, dst_path)
    
    print(f"Split complete! Training data in {train_dir}, validation data in {val_dir}")

if __name__ == "__main__":
    data_dir = "1_input_images/scut_fbp5500"  # Relative to the project root, adjust if needed
    output_dir = "2_train_val_split/scut_fbp5500"
    create_val_split(data_dir, output_dir)