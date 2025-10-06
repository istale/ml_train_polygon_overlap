import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from dataset import create_dataloaders, save_dataset_to_file
from model import RectangleOverlapModel
import os
from datetime import datetime

def train_model(num_candidates: int = 3, 
                batch_size: int = 32,
                learning_rate: float = 1e-3,
                num_epochs: int = 50,
                device: str = 'mps' if torch.backends.mps.is_available() else 'cpu'):
    """
    Train the rectangle overlap detection model.
    
    Args:
        num_candidates: Number of candidate rectangles
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        num_epochs: Number of training epochs
        device: Device to use ('cuda' or 'cpu')
    """
    
    # Create output directory for logs and models
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"logs/run_{timestamp}"
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    
    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir=log_dir)
    
    print(f"Using device: {device}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        num_candidates=num_candidates,
        batch_size=batch_size,
        train_size=10000,
        val_size=2000,
        test_size=2000
    )
    
    # Save the training dataset to file
    print("Saving training dataset...")
    # Access the underlying dataset to get the raw data
    train_dataset = train_loader.dataset
    save_dataset_to_file(train_dataset.dataset, "train_data")
    
    # Create model
    model = RectangleOverlapModel(num_candidates=num_candidates)
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Training loop
    best_val_loss = float('inf')
    best_model_path = os.path.join(model_dir, f"best_model_{num_candidates}_candidates.pth")
    
    print("Starting training...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            
            # Calculate loss
            loss = criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1}/{num_epochs}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
        
        # Calculate average training loss and accuracy
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        # Calculate average validation loss and accuracy
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100. * val_correct / val_total
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Loss/Validation', avg_val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_accuracy, epoch)
        writer.add_scalar('Accuracy/Validation', val_accuracy, epoch)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f'  Saved new best model with validation loss: {best_val_loss:.4f}')
    
    # Test phase
    print("\nTesting the best model...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = output.max(1)
            test_total += target.size(0)
            test_correct += predicted.eq(target).sum().item()
    
    avg_test_loss = test_loss / len(test_loader)
    test_accuracy = 100. * test_correct / test_total
    
    print(f'Test Loss: {avg_test_loss:.4f}, Test Acc: {test_accuracy:.2f}%')
    
    # Log test results to TensorBoard
    writer.add_scalar('Loss/Test', avg_test_loss, 0)
    writer.add_scalar('Accuracy/Test', test_accuracy, 0)
    
    # Close TensorBoard writer
    writer.close()
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Model saved to: {best_model_path}")
    print(f"TensorBoard logs saved to: {log_dir}")

if __name__ == "__main__":
    # Train with 3 candidates
    train_model(num_candidates=3, num_epochs=50)
