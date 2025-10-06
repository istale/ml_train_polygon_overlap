import torch
import torch.nn as nn
import torch.optim as optim
from dataset import RectangleOverlapDataset

def simple_model_test():
    """
    Simple test to check if the basic model works with a small dataset
    """
    print("Creating small dataset...")
    # Create a small dataset for testing
    train_dataset = RectangleOverlapDataset(num_candidates=3, size=100)
    
    # Create a simple model
    from model import RectangleOverlapModel
    model = RectangleOverlapModel(num_candidates=3)
    
    # Create a simple dataloader
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=10, shuffle=True)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Testing model with 5 batches...")
    for epoch in range(5):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            if batch_idx >= 5:  # Only test first 5 batches
                break
                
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
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            print(f"Epoch {epoch+1}, Batch {batch_idx}: Loss = {loss.item():.4f}")
        
        avg_loss = total_loss / min(5, len(train_loader))
        accuracy = 100. * correct / total
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        # Show some sample predictions vs targets
        if epoch == 0:
            print("Sample predictions (first batch):")
            _, predicted = output.max(1)
            for i in range(min(5, len(target))):
                print(f"  Target: {target[i]}, Predicted: {predicted[i]}")

if __name__ == "__main__":
    simple_model_test()
