import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class FacialClassifier(nn.Module):
    """
    Multi-task learning model for facial analysis using EfficientNet backbone.
    Simultaneously performs gender and attractiveness classification.
    """
    def __init__(self, efficientnet_version='b2', pretrained=True):
        super().__init__()
        
        # Load the appropriate EfficientNet backbone
        if efficientnet_version == 'b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = 1280
        elif efficientnet_version == 'b1':
            self.backbone = models.efficientnet_b1(pretrained=pretrained)
            num_features = 1280
        elif efficientnet_version == 'b2':
            self.backbone = models.efficientnet_b2(pretrained=pretrained)
            num_features = 1408
        elif efficientnet_version == 'b3':
            self.backbone = models.efficientnet_b3(pretrained=pretrained)
            num_features = 1536
        else:
            raise ValueError(f"Unsupported EfficientNet version: {efficientnet_version}")
        
        # Remove the classifier to get features only
        self.backbone.classifier = nn.Identity()
        
        # Shared feature extractor with increased dropout and batch normalization
        self.shared = nn.Sequential(
            nn.Dropout(0.4),  # Increased from 0.2 to 0.4
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),  # Added batch normalization
            nn.Dropout(0.4)  # Additional dropout layer
        )
        
        # Task-specific heads
        self.gender_classifier = nn.Linear(512, 2)  # binary: male/female
        self.attractiveness_classifier = nn.Linear(512, 2)  # binary: attractive/not
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            dict: Dictionary containing gender and attractiveness logits
        """
        # Extract features from the backbone
        features = self.backbone(x)
        
        # Pass through shared layers
        shared_features = self.shared(features)
        
        # Task-specific predictions
        gender_logits = self.gender_classifier(shared_features)
        attractiveness_logits = self.attractiveness_classifier(shared_features)
        
        return {
            'gender': gender_logits,
            'attractiveness': attractiveness_logits
        }
    
    def freeze_backbone(self):
        """Freeze the backbone to only train the heads initially."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze the backbone for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class MultitaskLoss(nn.Module):
    """
    Weighted multi-task loss function.
    Combines losses from multiple tasks with task-specific weights.
    """
    def __init__(self, gender_weight=1.0, attractiveness_weight=1.0):
        super().__init__()
        self.gender_weight = gender_weight
        self.attractiveness_weight = attractiveness_weight
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, outputs, targets):
        """
        Calculate the combined loss.
        
        Args:
            outputs (dict): Dictionary containing model outputs with keys 'gender' and 'attractiveness'
            targets (dict): Dictionary containing target labels with keys 'gender' and 'attractiveness'
            
        Returns:
            torch.Tensor: Combined weighted loss
        """
        gender_loss = self.criterion(outputs['gender'], targets['gender'])
        attractiveness_loss = self.criterion(outputs['attractiveness'], targets['attractiveness'])
        
        # Combine losses with weights
        total_loss = self.gender_weight * gender_loss + self.attractiveness_weight * attractiveness_loss
        
        # Return individual losses as well for monitoring
        return total_loss, gender_loss, attractiveness_loss