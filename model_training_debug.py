import torch
import torch.nn as nn
from dataset import create_dataloaders, RectangleOverlapDataset
from model import RectangleOverlapModel

def debug_model_training():
    """
    Debug the training process to see if there are issues with model predictions
    that might be related to the "only one candidate shape overlap anchor shape" rule.
    """
    
    print("Creating dataset with 3 candidates...")
    # Create a small dataset for testing
    train_dataset = RectangleOverlapDataset(num_candidates=3, size=100)
    
    print("Creating dataloader...")
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=10, shuffle=True)
    
    print("Creating model...")
    model = RectangleOverlapModel(num_candidates=3)
    
    # Check a few samples from the dataset
    print("\nExamining first 5 samples from dataset:")
    for i in range(5):
        input_tensor, label = train_dataset[i]
        print(f"Sample {i}:")
        print(f"  Input shape: {input_tensor.shape}")
        print(f"  Label: {label}")
        
        # Extract rectangles for verification
        rectangles = []
        for j in range(4):  # 1 anchor + 3 candidates
            start_idx = j * 4
            end_idx = start_idx + 4
            rect = tuple(input_tensor[start_idx:end_idx].tolist())
            rectangles.append(rect)
        
        print(f"  Anchor: {rectangles[0]}")
        print(f"  Candidates: {rectangles[1:]}")
        
        # Verify the overlap
        anchor = rectangles[0]
        candidates = rectangles[1:]
        
        from dataset import calculate_iou
        overlaps = []
        for j, candidate in enumerate(candidates):
            iou = calculate_iou(anchor, candidate)
            if iou > 0.1:
                overlaps.append((j, iou))
        
        print(f"  Overlaps found: {overlaps}")
        print(f"  Expected label: {label}")
        if len(overlaps) == 1:
            expected_label = overlaps[0][0] + 1  # 1-based index
            print(f"  Expected based on overlap: {expected_label}")
            print(f"  Match: {expected_label == label}")
        print()
    
    # Test model on a batch
    print("Testing model with sample batch:")
    for batch_idx, (data, target) in enumerate(train_loader):
        if batch_idx >= 1:  # Just test first batch
            break
            
        print(f"Batch {batch_idx}:")
        print(f"  Data shape: {data.shape}")
        print(f"  Target shape: {target.shape}")
        print(f"  Targets: {target}")
        
        # Forward pass
        output = model(data)
        print(f"  Output shape: {output.shape}")
        print(f"  Sample outputs: {output[0]}")
        
        # Check predictions
        _, predicted = output.max(1)
        print(f"  Predictions: {predicted}")
        
        # Check accuracy for this batch
        correct = predicted.eq(target).sum().item()
        total = target.size(0)
        accuracy = 100. * correct / total
        print(f"  Batch accuracy: {accuracy:.2f}%")
        
        # Show some detailed examples
        print("\nDetailed comparison:")
        for i in range(min(5, len(target))):
            print(f"  Sample {i}: Target={target[i]}, Predicted={predicted[i]}")
            if target[i] != predicted[i]:
                print(f"    MISMATCH: Expected overlap index {target[i]}, but model predicted {predicted[i]}")
        
        break

if __name__ == "__main__":
    debug_model_training()
