import pickle
import numpy as np
from dataset import calculate_iou, find_overlapping_candidate

def analyze_train_data(filename="train_data.pkl"):
    """
    Analyze the training data to identify samples that don't follow 
    the "only one candidate shape overlap anchor shape" rule.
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
    
    # Analyze each sample
    problematic_samples = []
    
    for i, (rectangles, overlap_idx) in enumerate(dataset):
        anchor_rect = rectangles[0]
        candidate_rects = rectangles[1:]
        
        # Find all overlapping candidates
        overlapping_indices = []
        for j, rect in enumerate(candidate_rects):
            iou = calculate_iou(anchor_rect, rect)
            if iou > 0.1:  # Using the same threshold as in generate_dataset_with_unique_overlap
                overlapping_indices.append(j)
        
        # Check if we have exactly one overlap
        if len(overlapping_indices) != 1:
            problematic_samples.append({
                'index': i,
                'overlap_count': len(overlapping_indices),
                'overlap_indices': overlapping_indices,
                'rectangles': rectangles,
                'expected_overlap_idx': overlap_idx
            })
    
    # Print results
    print(f"\nAnalysis Results:")
    print(f"Total samples: {len(dataset)}")
    print(f"Problematic samples: {len(problematic_samples)}")
    
    if problematic_samples:
        print(f"\nProblematic samples details:")
        for sample in problematic_samples[:10]:  # Show first 10 problematic samples
            print(f"Sample {sample['index']}:")
            print(f"  Overlapping candidates count: {sample['overlap_count']}")
            print(f"  Overlapping indices: {sample['overlap_indices']}")
            print(f"  Expected overlap index: {sample['expected_overlap_idx']}")
            print()
        
        if len(problematic_samples) > 10:
            print(f"... and {len(problematic_samples) - 10} more problematic samples")
    else:
        print("No problematic samples found. All samples follow the rule.")
    
    return problematic_samples

if __name__ == "__main__":
    analyze_train_data()
