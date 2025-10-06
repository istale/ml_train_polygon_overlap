import pickle
import numpy as np
from dataset import calculate_iou, generate_random_rectangles

def detailed_analysis(filename="train_data.pkl"):
    """
    Perform a detailed analysis of the training data to understand 
    exactly what's happening with overlaps.
    """
    
    # Load the dataset
    try:
        with open(filename, 'rb') as f:
            dataset = pickle.load(f)
        print(f"Loaded {len(dataset)} samples from {filename}")
    except FileNotFoundError:
        print(f"Dataset file {filename} not found.")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Analyze first few samples in detail
    print("\nDetailed Analysis of First 5 Samples:")
    print("=" * 50)
    
    for i in range(min(5, len(dataset))):
        rectangles, overlap_idx = dataset[i]
        anchor_rect = rectangles[0]
        candidate_rects = rectangles[1:]
        
        print(f"\nSample {i}:")
        print(f"  Anchor rectangle: {anchor_rect}")
        print(f"  Overlap index (expected): {overlap_idx}")
        
        # Check each candidate for overlap
        overlapping_indices = []
        for j, rect in enumerate(candidate_rects):
            iou = calculate_iou(anchor_rect, rect)
            print(f"  Candidate {j+1}: {rect} (IoU with anchor: {iou:.3f})")
            if iou > 0.1:
                overlapping_indices.append(j)
        
        print(f"  Found overlapping candidates: {overlapping_indices}")
        print(f"  Count of overlaps: {len(overlapping_indices)}")
        
        if len(overlapping_indices) == 1:
            expected_idx = overlapping_indices[0] + 1  # Convert to 1-based indexing
            print(f"  Expected index based on overlap: {expected_idx}")
            print(f"  Match with stored label: {expected_idx == overlap_idx}")
        else:
            print(f"  ERROR: This sample should not exist in a properly generated dataset!")
        
    # Check if there are any samples that might have problems
    print(f"\nChecking for potential inconsistencies:")
    inconsistent_samples = []
    
    for i, (rectangles, overlap_idx) in enumerate(dataset):
        anchor_rect = rectangles[0]
        candidate_rects = rectangles[1:]
        
        # Find all overlapping candidates
        overlapping_indices = []
        for j, rect in enumerate(candidate_rects):
            iou = calculate_iou(anchor_rect, rect)
            if iou > 0.1:
                overlapping_indices.append(j)
        
        # Check if the stored overlap index is consistent with actual overlaps
        if len(overlapping_indices) == 1:
            expected_idx = overlapping_indices[0] + 1  # Convert to 1-based indexing
            if expected_idx != overlap_idx:
                inconsistent_samples.append((i, overlap_idx, expected_idx, overlapping_indices))
        else:
            # This should not happen in properly generated data
            inconsistent_samples.append((i, overlap_idx, len(overlapping_indices), overlapping_indices))
    
    if inconsistent_samples:
        print(f"Found {len(inconsistent_samples)} inconsistent samples:")
        for sample_info in inconsistent_samples[:5]:  # Show first 5
            idx, stored_label, expected, overlap_indices = sample_info
            print(f"  Sample {idx}: Stored={stored_label}, Expected={expected}, Overlaps={overlap_indices}")
    else:
        print("No inconsistencies found in the dataset.")

if __name__ == "__main__":
    detailed_analysis()
