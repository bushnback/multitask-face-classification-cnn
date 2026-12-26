import os
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import json
import datetime
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from multiprocessing import freeze_support

from modules.dataset import SCUTFacialDataset, get_transforms, create_dataloaders
from modules.model import FacialClassifier, MultitaskLoss
from modules.train import train_model, evaluate_model, plot_training_history, plot_confusion_matrices
from step2_split_data import create_val_split

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=7, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_model = None
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        
    def __call__(self, val_loss, model):
        score = -val_loss  # Higher score is better
        
        if self.best_score is None:
            self.best_score = score
            self.best_model = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            
    def restore_weights(self, model):
        if self.restore_best_weights and self.best_model is not None:
            model.load_state_dict(self.best_model)

def set_seed(seed=42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def save_training_history(history, model_name, save_dir='./3_trained_models/training_history'):
    """
    Save training history to a folder with timestamp
    
    Args:
        history: Dictionary containing training history
        model_name: Name of the model (e.g., 'efficientnet_b0')
        save_dir: Directory to save history
    """
    # Create timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create directory if it doesn't exist
    history_dir = os.path.join(save_dir, f"{model_name}_{timestamp}")
    os.makedirs(history_dir, exist_ok=True)
    
    # Save history as JSON
    history_json = {}
    for key, value in history.items():
        if isinstance(value, list) and isinstance(value[0], (int, float, bool, str)):
            history_json[key] = value
        elif isinstance(value, list) and isinstance(value[0], np.ndarray):
            # Convert numpy arrays to lists
            history_json[key] = [arr.tolist() for arr in value]
        else:
            # Skip non-serializable types
            print(f"Skipping non-serializable history key: {key}")
    
    with open(os.path.join(history_dir, 'history.json'), 'w') as f:
        json.dump(history_json, f, indent=4)
    
    # Plot and save training curves
    # Loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(history_dir, 'loss_curve.png'))
    plt.close()
    
    # Gender accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_gender_acc'], label='Training Gender Accuracy')
    plt.plot(history['val_gender_acc'], label='Validation Gender Accuracy')
    plt.title('Gender Classification Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(history_dir, 'gender_accuracy.png'))
    plt.close()
    
    # Attractiveness accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_attr_acc'], label='Training Attractiveness Accuracy')
    plt.plot(history['val_attr_acc'], label='Validation Attractiveness Accuracy')
    plt.title('Attractiveness Classification Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(history_dir, 'attr_accuracy.png'))
    plt.close()
    
    print(f"Training history saved to {history_dir}")
    
    return history_dir

def main():
    # Define all parameters directly in the script
    input_dir = './1_input_images/scut_fbp5500'  # Labelled images in male/female folders
    data_dir = './2_train_val_split/scut_fbp5500'  # Train/val split created from input_dir
    save_dir = './3_trained_models'
    efficientnet_version = 'b0'  # Switch to smaller model
    batch_size = 32
    epochs = 50  # Max epochs with the backbone frozen (early stopping may end sooner)
    learning_rate = 0.0005  # Lower learning rate
    weight_decay = 5e-4  # Increased weight decay for regularization
    num_workers = 4
    seed = 42
    gender_weight = 1.0
    attr_weight = 1.5  # Increase weight for attractiveness task since it's harder
    freeze_backbone = True  # Freeze the backbone initially
    unfreeze_epochs = 15
    val_ratio = 0.2
    patience = 7  # Patience for early stopping
    enhanced_dataloader_functions = True # This randomly rotates images and tints to prevent overfitting

    # Set seed for reproducibility
    set_seed(seed)

    # Check if train/val split already exists
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    if not (os.path.exists(train_dir) and os.path.exists(val_dir)):
        print("Creating train/validation split...")
        create_val_split(input_dir, data_dir, val_ratio=val_ratio, seed=seed)
    else:
        print("Train/validation split already exists. Using existing split.")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create data loaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(data_dir, 
                                                  batch_size=batch_size,
                                                  num_workers=num_workers, 
                                                  enhanced=enhanced_dataloader_functions
                                                  )
    dataloaders = {'train': train_loader, 'val': val_loader}

    # Initialize model
    print(f"Initializing EfficientNet-{efficientnet_version} model...")
    model = FacialClassifier(
        efficientnet_version=efficientnet_version,
        pretrained=True
    )

    # Move model to device
    model = model.to(device)

    # Initialize loss function
    criterion = MultitaskLoss(
        gender_weight=gender_weight,
        attractiveness_weight=attr_weight
    )

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=patience)

    # Initially freeze backbone if using transfer learning approach
    if freeze_backbone:
        print("Freezing backbone for initial training...")
        model.freeze_backbone()
    
    # Initialize optimizer
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Initialize scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=learning_rate * 0.01
    )
    
    # Train the model with frozen backbone
    print("Starting training...")
    trained_model, frozen_history = train_model(
        model=model,
        dataloaders=dataloaders,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=epochs,
        early_stopping=early_stopping
    )

    # If backbone was frozen, unfreeze and continue training if specified
    if freeze_backbone and unfreeze_epochs > 0:
        print("Unfreezing backbone and continuing training...")
        model.unfreeze_backbone()
        
        # Reset optimizer with lower learning rate for fine-tuning
        optimizer = Adam(
            model.parameters(),
            lr=learning_rate * 0.1,
            weight_decay=weight_decay
        )
        
        # Reset scheduler
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=unfreeze_epochs,
            eta_min=learning_rate * 0.001
        )
        
        # Reset early stopping for fine-tuning phase
        early_stopping = EarlyStopping(patience=patience)
        
        # Continue training
        trained_model, unfreeze_history = train_model(
            model=model,
            dataloaders=dataloaders,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            num_epochs=unfreeze_epochs,
            early_stopping=early_stopping
        )
        
        # Merge histories
        for key in frozen_history:
            frozen_history[key].extend(unfreeze_history[key])
        
        history = frozen_history
    else:
        history = frozen_history

    # Save training history with timestamp
    history_dir = save_training_history(
        history=history,
        model_name=f"facial_classifier_efficientnet_{efficientnet_version}",
        save_dir='./3_trained_models/training_history'
    )

    # Plot training history
    plot_training_history(history, save_dir=history_dir)

    # Evaluate model on validation set
    print("Evaluating model...")
    results = evaluate_model(
        model=trained_model,
        dataloader=dataloaders['val'],
        criterion=criterion,
        device=device
    )

    # Print evaluation results
    print("\nEvaluation Results:")
    print(f"Total Loss: {results['total_loss']:.4f}")
    print(f"Gender - Loss: {results['gender_loss']:.4f}, Accuracy: {results['gender_accuracy']:.4f}, F1: {results['gender_f1']:.4f}")
    print(f"Attractiveness - Loss: {results['attr_loss']:.4f}, Accuracy: {results['attr_accuracy']:.4f}, F1: {results['attr_f1']:.4f}")

    # Plot confusion matrices
    plot_confusion_matrices(
        gender_cm=results['gender_confusion_matrix'],
        attr_cm=results['attr_confusion_matrix'],
        save_dir=history_dir
    )

    # Save the model
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model_path = os.path.join(save_dir, f"facial_classifier_efficientnet_{efficientnet_version}.pth")
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'efficientnet_version': efficientnet_version,
        'history': history,
        'results': {k: v for k, v in results.items() if not isinstance(v, np.ndarray)},
        'history_dir': history_dir  # Save reference to history directory
    }, model_path)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    freeze_support()  # Required for Windows
    main()