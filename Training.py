import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np

# Assuming we have these in the same directory
from SeizureDataset import get_dataloaders
from SeizureClassifier import SeizureClassifier

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha # List of weights [weight_class_0, weight_class_1]
        if self.alpha is not None:
             self.alpha = torch.tensor(self.alpha, dtype=torch.float32)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: [B, W, C] unnormalized logits
        # targets: [B, W] 
        B, W, C = inputs.shape
        inputs = inputs.view(B * W, C)
        targets = targets.view(B * W)
        
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(targets.device)[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def calculate_metrics(preds, targets):
    preds = preds.flatten()
    targets = targets.flatten()
    
    tp = np.sum((preds == 1) & (targets == 1))
    fp = np.sum((preds == 1) & (targets == 0))
    fn = np.sum((preds == 0) & (targets == 1))
    tn = np.sum((preds == 0) & (targets == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1

def train_model(data_dir, num_epochs=100, batch_size=16, win_len=300):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size, win_len=win_len, num_workers=4)
    
    model = SeizureClassifier(in_channels=3, samples_per_epoch=128, d_model=256, nhead=8, num_layers=4).to(device)
    
    # We heavily penalize missing a seizure. Seizure is class 1.
    criterion = FocalLoss(alpha=[0.2, 0.8], gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)
    
    best_f1 = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []
        
        # Training
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for X, Y in loop:
            # X: [B, win_len, 3, target_fs], Y: [B, win_len]
            X, Y = X.to(device), Y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(X) # [B, win_len, 2]
            
            # Calculate loss
            loss = criterion(logits, Y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X.size(0)
            
            # Store predictions for metrics
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            train_preds.append(preds)
            train_targets.append(Y.cpu().numpy())
            
            loop.set_postfix(loss=loss.item())
            
        train_loss /= len(train_loader.dataset)
        train_preds = np.concatenate(train_preds)
        train_targets = np.concatenate(train_targets)
        t_prec, t_rec, t_f1 = calculate_metrics(train_preds, train_targets)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        
        with torch.no_grad():
            loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for X, Y in loop:
                X, Y = X.to(device), Y.to(device)
                logits = model(X)
                loss = criterion(logits, Y)
                val_loss += loss.item() * X.size(0)
                
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                val_preds.append(preds)
                val_targets.append(Y.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        v_prec, v_rec, v_f1 = calculate_metrics(val_preds, val_targets)
        
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Prec: {t_prec:.4f} | Rec: {t_rec:.4f} | F1: {t_f1:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Prec: {v_prec:.4f} | Rec: {v_rec:.4f} | F1: {v_f1:.4f}")
        
        scheduler.step(v_f1)
        
        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save(model.state_dict(), "best_seizure_model_V2.pth")
            print("  --> Saved new best model!")
            
if __name__ == '__main__':
    data_dir = r"D:\Seizure data-processed"
    train_model(data_dir)
