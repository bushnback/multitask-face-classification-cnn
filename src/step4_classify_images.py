import argparse
import os
import torch
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import your existing classes
from modules.model import FacialClassifier
from modules.dataset import get_transforms

def load_celeba_attributes(attr_file):
    """
    Load CelebA attributes from the list_attr_celeba.txt file.
    
    Args:
        attr_file (str): Path to the list_attr_celeba.txt file
        
    Returns:
        dict: Dictionary mapping image names (without extension) to attributes
    """
    print(f"Loading CelebA attributes from {attr_file}...")
    attributes = {}
    
    with open(attr_file, 'r') as f:
        lines = f.readlines()
        
        # First line contains number of images
        num_images = int(lines[0].strip())
        
        # Second line contains attribute names
        attr_names = lines[1].strip().split()
        
        # Find indices for gender and attractiveness
        male_idx = attr_names.index('Male') if 'Male' in attr_names else None
        attractive_idx = attr_names.index('Attractive') if 'Attractive' in attr_names else None
        
        if male_idx is None or attractive_idx is None:
            print("Warning: Could not find 'Male' or 'Attractive' attributes in the file")
            return {}
        
        # Process each image's attributes
        for i in range(2, len(lines)):
            parts = lines[i].strip().split()
            if len(parts) <= 1:
                continue
                
            # Drop the extension: the list says .jpg but the aligned images are .png
            image_id = os.path.splitext(parts[0])[0]
            # Convert attribute values from -1/1 to 0/1
            # For gender: -1 (female) -> 0, 1 (male) -> 1
            male = 1 if int(parts[male_idx + 1]) == 1 else 0
            attractive = 1 if int(parts[attractive_idx + 1]) == 1 else 0
            
            attributes[image_id] = {
                'gender': male,  # 0=female, 1=male
                'attractive': attractive  # 0=not attractive, 1=attractive
            }
            
    print(f"Loaded attributes for {len(attributes)} images")
    return attributes

def find_latest_model(models_dir):
    """
    Find the most recently trained model. Models archived by reset_script.py
    are only used if there is nothing else.
    
    Args:
        models_dir (str): Folder containing the .pth files
        
    Returns:
        str: Path to the model, or None if there are no models
    """
    if not os.path.isdir(models_dir):
        return None
    names = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
    names = [f for f in names if not f.startswith('archived_')] or names
    return max((os.path.join(models_dir, f) for f in names), key=os.path.getmtime, default=None)

def find_files(folder, extensions):
    """List all files with the given extensions in a folder and its subfolders."""
    return sorted(os.path.join(root, f) for root, _, files in os.walk(folder)
                  for f in files if f.lower().endswith(tuple(extensions)))

def classify_images(model, input_folder, output_folder, device='cuda', confidence_threshold=0.0, 
                    celeba_attrs=None, max_images=0):
    """
    Classify images from input folder and organize them into output folder
    based on gender and attractiveness predictions.
    
    Args:
        model: Trained facial classifier model
        input_folder: Folder containing unlabeled images
        output_folder: Folder to save organized images
        device: Device to run inference on
        confidence_threshold: Minimum confidence required for classification (0.0-1.0)
        celeba_attrs: Dictionary of CelebA attributes (optional)
        max_images: Maximum number of images to process (0 for all)
    """
    # Create output directory structure if it doesn't exist
    for gender in ['male', 'female']:
        for attr in ['attractive', 'not_attractive']:
            os.makedirs(os.path.join(output_folder, gender, attr), exist_ok=True)
    
    # Create a directory for low-confidence predictions
    low_conf_dir = os.path.join(output_folder, 'low_confidence')
    os.makedirs(low_conf_dir, exist_ok=True)
    
    # Get validation transforms (no augmentation)
    transform = get_transforms(train=False)
    
    # Set model to evaluation mode
    model.eval()
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png']
    image_files = find_files(input_folder, image_extensions)
    
    # Limit number of images if specified
    if max_images > 0 and max_images < len(image_files):
        image_files = image_files[:max_images]
        print(f"Processing only the first {max_images} images")
    
    # Dictionary to store counts
    counts = {
        'male': {'attractive': 0, 'not_attractive': 0},
        'female': {'attractive': 0, 'not_attractive': 0},
        'low_confidence': 0
    }
    
    # For evaluation
    if celeba_attrs:
        y_true_gender = []
        y_pred_gender = []
        y_true_attr = []
        y_pred_attr = []
    
    # Process each image
    print(f"Processing {len(image_files)} images...")
    successful_count = 0
    
    for img_path in tqdm(image_files):
        img_name = os.path.basename(img_path)
        
        try:
            # Load and transform image
            image = Image.open(img_path).convert('RGB')
            img_tensor = transform(image).unsqueeze(0).to(device)
            
            # Run inference
            with torch.no_grad():
                # Ensure model is in eval mode before every inference
                model.eval()
                outputs = model(img_tensor)
                
                # Handle dictionary outputs from model
                if isinstance(outputs, dict):
                    if 'gender' in outputs and 'attractiveness' in outputs:
                        gender_logits = outputs['gender']
                        attr_logits = outputs['attractiveness']
                    else:
                        print(f"Warning: Dictionary output missing required keys for {img_name}. Skipping...")
                        continue
                elif isinstance(outputs, (tuple, list)) and len(outputs) == 2:
                    # Original expected format: (gender_logits, attr_logits)
                    gender_logits, attr_logits = outputs
                else:
                    print(f"Warning: Unexpected model output format for {img_name}. Skipping...")
                    continue
                
                # Get predictions
                gender_pred = torch.argmax(gender_logits, dim=1).item()
                attr_pred = torch.argmax(attr_logits, dim=1).item()
                
                # Get confidence scores
                gender_probs = torch.softmax(gender_logits, dim=1)
                attr_probs = torch.softmax(attr_logits, dim=1)
                gender_conf = gender_probs[0][gender_pred].item()
                attr_conf = attr_probs[0][attr_pred].item()
                
                # Check if confidence is above threshold
                if gender_conf < confidence_threshold or attr_conf < confidence_threshold:
                    # Save to low confidence directory
                    dest_path = os.path.join(low_conf_dir, f"{os.path.splitext(img_name)[0]}_g{gender_conf:.2f}_a{attr_conf:.2f}{os.path.splitext(img_name)[1]}")
                    shutil.copy2(img_path, dest_path)
                    counts['low_confidence'] += 1
                    continue
                
                # Map predictions to classes - FIXED GENDER MAPPING
                # SWAPPED: 1=female, 0=male (opposite of what we originally expected)
                gender_class = 'female' if gender_pred == 1 else 'male'
                attr_class = 'not_attractive' if attr_pred == 0 else 'attractive'  # 0=not attractive, 1=attractive
                
                # Destination folder
                dest_folder = os.path.join(output_folder, gender_class, attr_class)
                
                # Copy file to appropriate folder with confidence in filename
                base, ext = os.path.splitext(img_name)
                new_name = f"{base}_g{gender_conf:.2f}_a{attr_conf:.2f}{ext}"
                shutil.copy2(img_path, os.path.join(dest_folder, new_name))
                
                # Update counts
                counts[gender_class][attr_class] += 1
                successful_count += 1
                
                # If we have CelebA attributes, add to evaluation data
                image_id = os.path.splitext(img_name)[0]
                if celeba_attrs and image_id in celeba_attrs:
                    true_attrs = celeba_attrs[image_id]
                    y_true_gender.append(true_attrs['gender'])
                    
                    # Need to swap the predicted value for evaluation to match CelebA format
                    # Model: 1=female, 0=male, but CelebA: 0=female, 1=male
                    y_pred_gender.append(1 - gender_pred)  # Swap 0->1, 1->0
                        
                    y_true_attr.append(true_attrs['attractive'])
                    y_pred_attr.append(attr_pred)
                
        except Exception as e:
            print(f"Error processing {img_name}: {e}")
    
    # Print summary
    print("\nClassification complete!")
    print(f"Successfully processed: {successful_count}/{len(image_files)} images")
    print("Classification summary:")
    for gender in ['male', 'female']:
        for attr in ['attractive', 'not_attractive']:
            print(f"{gender} / {attr}: {counts[gender][attr]} images")
    
    print(f"Low confidence predictions: {counts['low_confidence']} images")
    
    total = sum(sum(category.values()) for category in counts.values() if isinstance(category, dict))
    total += counts['low_confidence']
    print(f"Total classified: {total} images")
    print(f"Results saved to {output_folder}")
    
    # Evaluate against CelebA attributes if available
    if celeba_attrs and y_true_gender and y_pred_gender:
        print("\nEvaluation against CelebA attributes:")
        print(f"Scored {len(y_true_gender)} confident predictions ({counts['low_confidence']} low-confidence images not scored)")
        
        # Gender metrics
        gender_accuracy = accuracy_score(y_true_gender, y_pred_gender)
        gender_precision = precision_score(y_true_gender, y_pred_gender, average='binary')
        gender_recall = recall_score(y_true_gender, y_pred_gender, average='binary')
        gender_f1 = f1_score(y_true_gender, y_pred_gender, average='binary')
        gender_cm = confusion_matrix(y_true_gender, y_pred_gender)
        
        print("\nGender Classification Metrics:")
        print(f"Accuracy: {gender_accuracy:.4f}")
        print(f"Precision: {gender_precision:.4f}")
        print(f"Recall: {gender_recall:.4f}")
        print(f"F1 Score: {gender_f1:.4f}")
        print("Confusion Matrix:")
        print("             Predicted")
        print("             Female  Male")
        print(f"Actual Female  {gender_cm[0][0]}     {gender_cm[0][1]}")
        print(f"       Male    {gender_cm[1][0]}     {gender_cm[1][1]}")
        
        # Attractiveness metrics
        attr_accuracy = accuracy_score(y_true_attr, y_pred_attr)
        attr_precision = precision_score(y_true_attr, y_pred_attr, average='binary')
        attr_recall = recall_score(y_true_attr, y_pred_attr, average='binary')
        attr_f1 = f1_score(y_true_attr, y_pred_attr, average='binary')
        attr_cm = confusion_matrix(y_true_attr, y_pred_attr)
        
        print("\nAttractiveness Classification Metrics:")
        print(f"Accuracy: {attr_accuracy:.4f}")
        print(f"Precision: {attr_precision:.4f}")
        print(f"Recall: {attr_recall:.4f}")
        print(f"F1 Score: {attr_f1:.4f}")
        print("Confusion Matrix:")
        print("                  Predicted")
        print("                  Not Attr.  Attractive")
        print(f"Actual Not Attr.  {attr_cm[0][0]}        {attr_cm[0][1]}")
        print(f"       Attractive {attr_cm[1][0]}        {attr_cm[1][1]}")

def main():
    parser = argparse.ArgumentParser(description="Sort new photos with a trained network")
    parser.add_argument('--model', help="Path to a .pth file (default: the network included with the project)")
    args = parser.parse_args()

    # Other parameters are set directly in the code
    default_model = './3_trained_models/attractiveness_b0_final.pth'  # The network behind the project's results
    input_folder = './1_input_images/celeba/PUT_CELEBA_PHOTOS_HERE'  # Folder containing unlabeled images
    output_folder = './4_output_images/celeba'  # Folder to save organized images
    if args.model:
        model_path = args.model
    elif os.path.exists(default_model):
        model_path = default_model
    else:
        model_path = find_latest_model('./3_trained_models')
    confidence_threshold = 0.70  # Minimum confidence required (adjust as needed)
    max_images = 0  # Maximum number of images to process (0 for all)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Device to run inference on
    
    # Check that there is something to classify and a model to do it with
    if not find_files(input_folder, ['.jpg', '.jpeg', '.png']):
        print(f"No photos found. Put the CelebA download in {input_folder}")
        return
    if model_path is None:
        print("No trained model found. Run step 3 first: python src/step3_train_model.py")
        return
    
    # Load CelebA attributes if file exists
    celeba_attrs = None
    attr_files = find_files(input_folder, ['list_attr_celeba.txt'])
    if attr_files:
        celeba_attrs = load_celeba_attributes(attr_files[0])
    else:
        print(f"Warning: list_attr_celeba.txt not found in {input_folder}. No evaluation will be performed.")
    
    # Load model checkpoint with weights_only=False to address PyTorch 2.6+ changes
    print(f"Loading model from {model_path}...")
    try:
        # First try with weights_only=False (for PyTorch 2.6+)
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Fallback for older PyTorch versions that don't have weights_only parameter
        checkpoint = torch.load(model_path, map_location=device)
    
    # Initialize model
    efficientnet_version = checkpoint.get('efficientnet_version', 'b0')
    model = FacialClassifier(efficientnet_version=efficientnet_version, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Force model to evaluation mode for batch normalization to work properly
    model.eval()
    
    # Additionally, ensure all BatchNorm layers have track_running_stats=True and momentum=0
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
            module.track_running_stats = True
            module.momentum = 0
            # Ensure the module is in eval mode
            module.eval()
    
    print(f"Using device: {device}")
    print(f"Confidence threshold: {confidence_threshold}")
    print(f"Maximum images to process: {max_images if max_images > 0 else 'All'}")
    print("Model set to evaluation mode")
    print("Using FIXED gender mapping: 1=female, 0=male")
    
    # Classify images
    classify_images(
        model=model,
        input_folder=input_folder,
        output_folder=output_folder,
        device=device,
        confidence_threshold=confidence_threshold,
        celeba_attrs=celeba_attrs,
        max_images=max_images
    )

if __name__ == "__main__":
    main()