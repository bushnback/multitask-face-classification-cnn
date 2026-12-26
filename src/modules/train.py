import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import time
import copy
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import os

def train_model(model, dataloaders, criterion, optimizer, scheduler, device, num_epochs=25, early_stopping=None):
    """
    Train the multi-task model with optional early stopping.
    
    Args:
        model: The neural network model
        dataloaders: Dictionary with 'train' and 'val' dataloaders
        criterion: Loss function
        optimizer: Optimizer function
        scheduler: Learning rate scheduler
        device: Device to run the training on (cuda/cpu)
        num_epochs: Number of epochs to train for
        early_stopping: Optional EarlyStopping object to prevent overfitting
        
    Returns:
        model: The trained model
        history: Dictionary containing training history
    """
    since = time.time()
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_gender_acc': [], 'val_gender_acc': [],
        'train_attr_acc': [], 'val_attr_acc': [],
        'train_gender_loss': [], 'val_gender_loss': [],
        'train_attr_loss': [], 'val_attr_loss': []
    }
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)
        
        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode
                
            running_loss = 0.0
            running_gender_loss = 0.0
            running_attr_loss = 0.0
            
            # For accuracy calculation
            gender_preds = []
            gender_labels = []
            attr_preds = []
            attr_labels = []
            
            # Iterate over data
            for inputs in tqdm(dataloaders[phase], desc=phase):
                images = inputs['image'].to(device)
                targets = {
                    'gender': inputs['gender'].to(device),
                    'attractiveness': inputs['attractiveness'].to(device)
                }
                
                # Zero the parameter gradients
                optimizer.zero_grad()
                
                # Forward pass - track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(images)
                    
                    # Calculate loss
                    loss, gender_loss, attr_loss = criterion(outputs, targets)
                    
                    # Get predictions
                    _, gender_pred = torch.max(outputs['gender'], 1)
                    _, attr_pred = torch.max(outputs['attractiveness'], 1)
                    
                    # Save predictions and labels for accuracy calculation
                    gender_preds.extend(gender_pred.cpu().numpy())
                    gender_labels.extend(targets['gender'].cpu().numpy())
                    attr_preds.extend(attr_pred.cpu().numpy())
                    attr_labels.extend(targets['attractiveness'].cpu().numpy())
                    
                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                # Statistics
                running_loss += loss.item() * images.size(0)
                running_gender_loss += gender_loss.item() * images.size(0)
                running_attr_loss += attr_loss.item() * images.size(0)
            
            if phase == 'train' and scheduler:
                scheduler.step()
                
            # Calculate epoch metrics
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_gender_loss = running_gender_loss / len(dataloaders[phase].dataset)
            epoch_attr_loss = running_attr_loss / len(dataloaders[phase].dataset)
            
            # Calculate accuracy
            gender_acc = accuracy_score(gender_labels, gender_preds)
            attr_acc = accuracy_score(attr_labels, attr_preds)
            
            # Record history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_gender_acc'].append(gender_acc)
                history['train_attr_acc'].append(attr_acc)
                history['train_gender_loss'].append(epoch_gender_loss)
                history['train_attr_loss'].append(epoch_attr_loss)
            else:
                history['val_loss'].append(epoch_loss)
                history['val_gender_acc'].append(gender_acc)
                history['val_attr_acc'].append(attr_acc)
                history['val_gender_loss'].append(epoch_gender_loss)
                history['val_attr_loss'].append(epoch_attr_loss)
            
            # Print metrics
            print(f'{phase} Loss: {epoch_loss:.4f}, Gender Acc: {gender_acc:.4f}, Attr Acc: {attr_acc:.4f}')
            
            # Deep copy the model if it's the best so far
            if phase == 'val' and (gender_acc + attr_acc) / 2 > best_acc:
                best_acc = (gender_acc + attr_acc) / 2
                best_model_wts = copy.deepcopy(model.state_dict())
        
        # Early stopping after validation phase
        if early_stopping is not None and len(history['val_loss']) > 0:
            current_val_loss = history['val_loss'][-1]
            early_stopping(current_val_loss, model)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break
                
        print()
    
    # Calculate total training time
    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best average Acc: {best_acc:.4f}')
    
    # Load best model weights - either from early stopping or best validation accuracy
    if early_stopping is not None and early_stopping.restore_best_weights:
        model.load_state_dict(early_stopping.best_model)
        print("Loaded best model weights from early stopping")
    else:
        model.load_state_dict(best_model_wts)
        print("Loaded best model weights from best validation accuracy")
        
    return model, history


def evaluate_model(model, dataloader, criterion, device):
    """
    Evaluate the model performance in detail.
    
    Args:
        model: The neural network model
        dataloader: Validation or test dataloader
        criterion: Loss function
        device: Device to run evaluation on (cuda/cpu)
        
    Returns:
        dict: Dictionary with detailed metrics for both tasks
    """
    model.eval()
    
    running_loss = 0.0
    running_gender_loss = 0.0
    running_attr_loss = 0.0
    
    # For metrics calculation
    gender_preds = []
    gender_labels = []
    attr_preds = []
    attr_labels = []
    
    # No gradient calculation needed
    with torch.no_grad():
        for inputs in tqdm(dataloader, desc='Evaluating'):
            images = inputs['image'].to(device)
            targets = {
                'gender': inputs['gender'].to(device),
                'attractiveness': inputs['attractiveness'].to(device)
            }
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss
            loss, gender_loss, attr_loss = criterion(outputs, targets)
            
            # Get predictions
            _, gender_pred = torch.max(outputs['gender'], 1)
            _, attr_pred = torch.max(outputs['attractiveness'], 1)
            
            # Save predictions and labels for metrics calculation
            gender_preds.extend(gender_pred.cpu().numpy())
            gender_labels.extend(targets['gender'].cpu().numpy())
            attr_preds.extend(attr_pred.cpu().numpy())
            attr_labels.extend(targets['attractiveness'].cpu().numpy())
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            running_gender_loss += gender_loss.item() * images.size(0)
            running_attr_loss += attr_loss.item() * images.size(0)
    
    # Calculate metrics
    total_loss = running_loss / len(dataloader.dataset)
    gender_loss = running_gender_loss / len(dataloader.dataset)
    attr_loss = running_attr_loss / len(dataloader.dataset)
    
    gender_acc = accuracy_score(gender_labels, gender_preds)
    gender_f1 = f1_score(gender_labels, gender_preds, average='weighted')
    gender_cm = confusion_matrix(gender_labels, gender_preds)
    
    attr_acc = accuracy_score(attr_labels, attr_preds)
    attr_f1 = f1_score(attr_labels, attr_preds, average='weighted')
    attr_cm = confusion_matrix(attr_labels, attr_preds)
    
    # Compile results
    results = {
        'total_loss': total_loss,
        'gender_loss': gender_loss,
        'gender_accuracy': gender_acc,
        'gender_f1': gender_f1,
        'gender_confusion_matrix': gender_cm,
        'attr_loss': attr_loss,
        'attr_accuracy': attr_acc,
        'attr_f1': attr_f1,
        'attr_confusion_matrix': attr_cm
    }
    
    return results


def plot_training_history(history, save_dir=None):
    """
    Plot the training and validation metrics.
    
    Args:
        history: Dictionary containing training history
        save_dir: Optional directory to save the figures
    """
    # Create a figure with subplots
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot Loss
    axs[0, 0].plot(history['train_loss'], label='Train Loss')
    axs[0, 0].plot(history['val_loss'], label='Validation Loss')
    axs[0, 0].set_title('Total Loss')
    axs[0, 0].set_xlabel('Epoch')
    axs[0, 0].set_ylabel('Loss')
    axs[0, 0].legend()
    axs[0, 0].grid(True)
    
    # Plot Gender Accuracy
    axs[0, 1].plot(history['train_gender_acc'], label='Train Accuracy')
    axs[0, 1].plot(history['val_gender_acc'], label='Validation Accuracy')
    axs[0, 1].set_title('Gender Classification Accuracy')
    axs[0, 1].set_xlabel('Epoch')
    axs[0, 1].set_ylabel('Accuracy')
    axs[0, 1].legend()
    axs[0, 1].grid(True)
    
    # Plot Attractiveness Accuracy
    axs[1, 0].plot(history['train_attr_acc'], label='Train Accuracy')
    axs[1, 0].plot(history['val_attr_acc'], label='Validation Accuracy')
    axs[1, 0].set_title('Attractiveness Classification Accuracy')
    axs[1, 0].set_xlabel('Epoch')
    axs[1, 0].set_ylabel('Accuracy')
    axs[1, 0].legend()
    axs[1, 0].grid(True)
    
    # Plot Task-specific Losses
    axs[1, 1].plot(history['train_gender_loss'], label='Train Gender Loss')
    axs[1, 1].plot(history['val_gender_loss'], label='Val Gender Loss')
    axs[1, 1].plot(history['train_attr_loss'], label='Train Attr Loss')
    axs[1, 1].plot(history['val_attr_loss'], label='Val Attr Loss')
    axs[1, 1].set_title('Task-specific Losses')
    axs[1, 1].set_xlabel('Epoch')
    axs[1, 1].set_ylabel('Loss')
    axs[1, 1].legend()
    axs[1, 1].grid(True)
    
    plt.tight_layout()
    
    # Save figure if directory is provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300)
    else:
        plt.savefig('training_history.png')
    
    plt.show()


def plot_confusion_matrices(gender_cm, attr_cm, save_dir=None):
    """
    Plot confusion matrices for both tasks.
    
    Args:
        gender_cm: Confusion matrix for gender classification
        attr_cm: Confusion matrix for attractiveness classification
        save_dir: Optional directory to save the figures
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Gender confusion matrix
    sns.heatmap(gender_cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
    ax1.set_title('Gender Classification')
    ax1.set_xlabel('Predicted Labels')
    ax1.set_ylabel('True Labels')
    ax1.set_xticklabels(['Male', 'Female'])
    ax1.set_yticklabels(['Male', 'Female'])
    
    # Attractiveness confusion matrix
    sns.heatmap(attr_cm, annot=True, fmt='d', cmap='Blues', ax=ax2)
    ax2.set_title('Attractiveness Classification')
    ax2.set_xlabel('Predicted Labels')
    ax2.set_ylabel('True Labels')
    ax2.set_xticklabels(['Not Attractive', 'Attractive'])
    ax2.set_yticklabels(['Not Attractive', 'Attractive'])
    
    plt.tight_layout()
    
    # Save figure if directory is provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'confusion_matrices.png'), dpi=300)
    else:
        plt.savefig('confusion_matrices.png')
    
    plt.show()