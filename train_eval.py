import torch
import torch.nn as nn
import torch.optim as optim
from data import get_dataloaders
from model import HybridFERModel
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import classification_report, confusion_matrix

# Focal Loss implementation
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=1.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    def forward(self, logits, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(logits, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

# Label Smoothing implementation
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.1):
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
    def forward(self, x, target):
        logprobs = nn.functional.log_softmax(x, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(logprobs)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * logprobs, dim=-1))

# Combined Loss Function
class CombinedLoss(nn.Module):
    def __init__(self, num_classes, focal_gamma=2.0, focal_alpha=1.0, smoothing=0.1):
        super().__init__()
        self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.label_smoothing = LabelSmoothingLoss(classes=num_classes, smoothing=smoothing)
        
    def forward(self, logits, targets):
        focal = self.focal_loss(logits, targets)
        smooth = self.label_smoothing(logits, targets)
        return focal + smooth

def train_one_epoch(model, loader, optimizer, criterion, device, aux_loss_weight=0.1):
    model.train()
    total, correct, running_loss = 0, 0, 0.0
    running_aux_loss = 0.0
    
    for imgs, labels in tqdm(loader, desc='Training', unit='batch'):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Forward pass
        outputs, aux_loss = model(imgs)

        # Compute main loss
        main_loss = criterion(outputs, labels)

        # Combine losses
        total_loss = main_loss + aux_loss_weight * aux_loss

        # Backward pass
        total_loss.backward()
        optimizer.step()

        # Update statistics
        running_loss += main_loss.item() * imgs.size(0)
        running_aux_loss += aux_loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += imgs.size(0)
    
    # Calculate average losses
    avg_main_loss = running_loss / total
    avg_aux_loss = running_aux_loss / total
    acc = 100. * correct / total
    
    return avg_main_loss, avg_aux_loss, acc
# No TensorBoard logging here; handled in main loop

def evaluate(model, loader, criterion, device, idx_to_class, aux_loss_weight=0.1):
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    running_aux_loss = 0.0
    num_classes = len(idx_to_class)
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc='Evaluating', unit='batch'):
            imgs, labels = imgs.to(device), labels.to(device)

            # Forward pass
            outputs, aux_loss = model(imgs)

            # Compute losses
            main_loss = criterion(outputs, labels)
            total_loss = main_loss + aux_loss_weight * aux_loss

            # Update statistics
            running_loss += main_loss.item() * imgs.size(0)
            running_aux_loss += aux_loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += imgs.size(0)

            # Gather labels for metrics
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            # Calculate per-class accuracy
            for i in range(len(labels)):
                label = labels[i]
                pred = preds[i]
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1

    # Calculate average losses and accuracy
    avg_main_loss = running_loss / total
    avg_aux_loss = running_aux_loss / total
    acc = 100. * correct / total

    # Print per-class accuracy
    print('\nPer-class Accuracy:')
    for i in range(num_classes):
        if class_total[i] > 0:
            class_acc = 100. * class_correct[i] / class_total[i]
            print(f'Class {idx_to_class[i]}: {class_acc:.2f}%')

    # Detailed classification report
    print('\nClassification Report:')
    print(classification_report(all_labels, all_preds, target_names=[idx_to_class[i] for i in range(num_classes)]))

    # Confusion matrix
    print('Confusion Matrix:')
    print(confusion_matrix(all_labels, all_preds))

    # No TensorBoard logging here; handled in main loop
    return avg_main_loss, avg_aux_loss, acc

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.join('archive (1)', 'FER2013Plus')
    train_img_dir = os.path.join(base_dir, 'Images', 'FER2013Train')
    train_csv = os.path.join(base_dir, 'Labels', 'FER2013Train', 'label.csv')
    test_img_dir = os.path.join(base_dir, 'Images', 'FER2013Test')
    test_csv = os.path.join(base_dir, 'Labels', 'FER2013Test', 'label.csv')
    
    train_loader, test_loader, idx_to_class = get_dataloaders(
        train_img_dir, train_csv, test_img_dir, test_csv,
        batch_size=64, num_workers=2,
        max_train_per_class=None,
        max_test_per_class=None
    )
    num_classes = len(idx_to_class)
    model = HybridFERModel(num_classes=num_classes).to(device)
    writer = SummaryWriter(log_dir='runs/fer_experiment')
    
    # Combined Loss Function
    criterion = CombinedLoss(
        num_classes=num_classes,
        focal_gamma=2.0,
        focal_alpha=1.0,
        smoothing=0.1
    ).to(device)
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.05
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=30,
        eta_min=1e-6
    )
    
    best_acc = 0.0
    early_stop_patience = 6
    no_improve_epochs = 0
    for epoch in range(1, 101):
        train_loss, train_aux_loss, train_acc = train_one_epoch(
    model, train_loader, optimizer, criterion, device
)
        test_loss, test_aux_loss, test_acc = evaluate(
            model, test_loader, criterion, device, idx_to_class
        )
        scheduler.step()
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train_main', train_loss, epoch)
        writer.add_scalar('Loss/train_aux', train_aux_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Loss/val_main', test_loss, epoch)
        writer.add_scalar('Loss/val_aux', test_aux_loss, epoch)
        writer.add_scalar('Accuracy/val', test_acc, epoch)
        
        print(f"\nEpoch {epoch}:")
        print(f"Train Loss: {train_loss:.4f} | Train Aux Loss: {train_aux_loss:.4f} | Train Accuracy: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Aux Loss: {test_aux_loss:.4f} | Test Accuracy: {test_acc:.2f}%")
        print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_hybridfer_model.pth')
            print("Best model saved.")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {early_stop_patience} epochs).")
                break

if __name__ == "__main__":
    main()