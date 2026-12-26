import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class PreserveAspectRatioResize:
    """
    Custom transform to resize images while preserving aspect ratio and padding to target size
    """
    def __init__(self, target_size):
        self.target_size = target_size if isinstance(target_size, tuple) else (target_size, target_size)
    
    def __call__(self, img):
        """
        Args:
            img (PIL Image): Image to be resized and padded.
        
        Returns:
            PIL Image: Resized and padded image.
        """
        # Get original dimensions
        width, height = img.size
        target_width, target_height = self.target_size
        
        # Calculate aspect ratios
        aspect_ratio = width / height
        target_aspect_ratio = target_width / target_height
        
        # Determine new dimensions to preserve aspect ratio
        if aspect_ratio > target_aspect_ratio:
            # Image is wider than target
            new_width = target_width
            new_height = int(new_width / aspect_ratio)
        else:
            # Image is taller than target
            new_height = target_height
            new_width = int(new_height * aspect_ratio)
        
        # Resize image preserving aspect ratio
        resized_img = img.resize((new_width, new_height), Image.LANCZOS)
        
        # Create new image with padding
        padded_img = Image.new("RGB", self.target_size, (0, 0, 0))
        
        # Calculate padding to center the image
        pad_width = (target_width - new_width) // 2
        pad_height = (target_height - new_height) // 2
        
        # Paste resized image onto padded image
        padded_img.paste(resized_img, (pad_width, pad_height))
        
        return padded_img

class SCUTFacialDataset(Dataset):
    """
    Dataset for SCUT facial analysis with multi-task learning.
    """
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images organized as:
                               data/
                               ├── male/
                               │   ├── attractive/
                               │   └── not_attractive/
                               └── female/
                                   ├── attractive/
                                   └── not_attractive/
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # Gender mapping: male=0, female=1
        # Attractiveness mapping: not_attractive=0, attractive=1
        
        # Parse directory structure to create samples list
        for gender in ['male', 'female']:
            gender_idx = 0 if gender == 'male' else 1
            gender_path = os.path.join(root_dir, gender)
            
            for attractiveness in ['attractive', 'not_attractive']:
                attr_idx = 1 if attractiveness == 'attractive' else 0
                attr_path = os.path.join(gender_path, attractiveness)
                
                for img_name in os.listdir(attr_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(attr_path, img_name)
                        self.samples.append((img_path, gender_idx, attr_idx))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, gender_label, attr_label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'gender': torch.tensor(gender_label, dtype=torch.long),
            'attractiveness': torch.tensor(attr_label, dtype=torch.long)
        }

# Define transformations
def get_transforms(train=True, augmentation_level='basic'):
    """
    Get transforms for training or validation with configurable augmentation.
    
    Args:
        train (bool): If True, returns transforms for training with augmentation.
                     If False, returns transforms for validation/testing.
        augmentation_level (str): Level of augmentation to apply ('basic' or 'enhanced').
                                 Only applicable when train=True.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if not train:
        return transforms.Compose([
            PreserveAspectRatioResize((260, 260)),  # Preserve aspect ratio
            transforms.ToTensor(),
            normalize
        ])
    
    # Training transforms
    if augmentation_level == 'basic':
        # Basic augmentation with aspect ratio preservation
        return transforms.Compose([
            PreserveAspectRatioResize((260, 260)),  # Preserve aspect ratio
            transforms.RandomHorizontalFlip(),  # Only horizontally flip as this preserves identity
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Slight color jitter
            transforms.ToTensor(),
            normalize
        ])
    elif augmentation_level == 'enhanced':
        # Enhanced augmentation with aspect ratio preservation
        return transforms.Compose([
            PreserveAspectRatioResize((280, 280)),  # Slightly larger for augmentation
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),  # Light transforms that preserve face
            transforms.RandomGrayscale(p=0.025),  # Occasional grayscale
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))  # Random erasing for occlusion robustness
        ])
    else:
        raise ValueError(f"Unsupported augmentation level: {augmentation_level}. Choose 'basic' or 'enhanced'.")

def create_dataloaders(data_dir, batch_size=32, num_workers=4, enhanced=False):
    """
    Create training and validation dataloaders.
    
    Args:
        data_dir (string): Directory with all the images.
        batch_size (int): Batch size.
        num_workers (int): Number of workers for data loading.
        enhanced (bool): If True, applies enhanced augmentation for training.
    """
    # Create datasets with appropriate transforms
    train_dataset = SCUTFacialDataset(
        root_dir=os.path.join(data_dir, 'train'),
        transform=get_transforms(train=True, augmentation_level='enhanced' if enhanced else 'basic')
    )
    
    val_dataset = SCUTFacialDataset(
        root_dir=os.path.join(data_dir, 'val'),
        transform=get_transforms(train=False)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Speeds up the host to device transfer
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader