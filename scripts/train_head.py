#!/usr/bin/env python3
"""
Train the perception head using synthetic data.
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.perception.backbone import DINOv2Backbone
from visiontouch.perception.head import PerceptionHead, DetectionLoss
from visiontouch.perception.transforms import ImageTransforms


class SyntheticDataset(Dataset):
    """Dataset for synthetic training images."""
    
    def __init__(self, data_dir: str, split: str = 'train', augment: bool = True):
        self.data_dir = Path(data_dir) / split
        self.augment = augment and split == 'train'
        
        # Load labels
        labels_path = self.data_dir / 'labels.json'
        with open(labels_path, 'r') as f:
            self.labels = json.load(f)
        
        print(f"Loaded {len(self.labels)} samples from {split}")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = self.labels[idx]
        
        # Load image
        img_path = self.data_dir / item['filename']
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get labels
        class_id = item['class_id']
        center = (item['center_x'], item['center_y'])
        
        # Augment if training
        if self.augment:
            image = ImageTransforms.augment_color(image)
            if np.random.random() > 0.5:
                image, center = ImageTransforms.augment_geometric(image, center)
        
        # Preprocess for DINOv2
        tensor = ImageTransforms.preprocess(image, size=(224, 224))
        
        # Convert labels to tensors
        class_id = torch.tensor(class_id, dtype=torch.long)
        center = torch.tensor(center, dtype=torch.float32)
        
        return tensor, class_id, center


def train_epoch(model_head, backbone, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model_head.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for images, class_ids, centers in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        class_ids = class_ids.to(device)
        centers = centers.to(device)
        
        # Extract features (frozen backbone)
        with torch.no_grad():
            features = backbone(images)
        
        # Forward through head
        class_logits, pred_centers = model_head(features)
        
        # Compute loss
        loss, _, _ = criterion(class_logits, pred_centers, class_ids, centers)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item() * images.size(0)
        _, predicted = class_logits.max(1)
        correct += (predicted == class_ids).sum().item()
        total += images.size(0)
    
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(model_head, backbone, dataloader, criterion, device):
    """Validate the model."""
    model_head.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    center_errors = []
    
    for images, class_ids, centers in tqdm(dataloader, desc="Validating", leave=False):
        images = images.to(device)
        class_ids = class_ids.to(device)
        centers = centers.to(device)
        
        # Extract features
        features = backbone(images)
        
        # Forward
        class_logits, pred_centers = model_head(features)
        
        # Compute loss
        loss, _, _ = criterion(class_logits, pred_centers, class_ids, centers)
        
        # Track metrics
        total_loss += loss.item() * images.size(0)
        _, predicted = class_logits.max(1)
        correct += (predicted == class_ids).sum().item()
        total += images.size(0)
        
        # Center error (in pixels, assuming 640x480)
        center_error = (pred_centers - centers).abs() * torch.tensor([640, 480], device=device)
        center_errors.append(center_error.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = correct / total
    avg_center_error = np.concatenate(center_errors).mean()
    
    return avg_loss, accuracy, avg_center_error


def main():
    parser = argparse.ArgumentParser(description="Train perception head")
    parser.add_argument('--data', type=str, default='data/synthetic',
                        help='Data directory')
    parser.add_argument('--output', type=str, default='models/perception_head.pth',
                        help='Output checkpoint path')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = SyntheticDataset(args.data, split='train', augment=True)
    val_dataset = SyntheticDataset(args.data, split='val', augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)
    
    # Initialize models
    print("Loading DINOv2 backbone...")
    backbone = DINOv2Backbone(device=device)
    
    print("Initializing perception head...")
    model_head = PerceptionHead(feature_dim=384, num_classes=5)
    model_head.to(device)
    
    # Setup training
    criterion = DetectionLoss(loc_weight=1.0)
    optimizer = optim.AdamW(model_head.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_val_loss = float('inf')
    best_epoch = 0
    
    print(f"\nStarting training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        # Train
        train_loss, train_acc = train_epoch(
            model_head, backbone, train_loader, optimizer, criterion, device
        )
        
        # Validate
        val_loss, val_acc, val_center_error = validate(
            model_head, backbone, val_loader, criterion, device
        )
        
        scheduler.step()
        
        # Print progress
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Center Error: {val_center_error:.1f}px")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            
            # Save checkpoint
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'head_state_dict': model_head.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, args.output)
            print(f"  → Saved best model (val_loss: {val_loss:.4f})")
    
    print(f"\nTraining complete!")
    print(f"Best model from epoch {best_epoch} with val_loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {args.output}")


if __name__ == '__main__':
    main()
