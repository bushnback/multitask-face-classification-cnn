import os
import shutil

#Run this to clear out the last run

# Clear existing train/val split to generate a new one
data_dir = './2_train_val_split/scut_fbp5500'
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val')

if os.path.exists(train_dir):
    shutil.rmtree(train_dir)
    print(f"Removed {train_dir}")
    
if os.path.exists(val_dir):
    shutil.rmtree(val_dir)
    print(f"Removed {val_dir}")

# Optionally, archive old model files instead of deleting them
models_dir = './3_trained_models'
if os.path.exists(models_dir):
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')
                   and f != 'attractiveness_b0_final.pth']  # Keep the included network as it is
    for i, file in enumerate(model_files):
        old_path = os.path.join(models_dir, file)
        new_path = os.path.join(models_dir, f"archived_{i}_{file}")
        os.rename(old_path, new_path)
        print(f"Archived {file} to {new_path}")

print("Reset complete. Ready to train from scratch.")