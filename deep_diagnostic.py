import pickle
from dataset import calculate_iou

def deep_diagnostic(filename="train_data.pkl"):
    """
    Deep diagnostic to verify that the training data actually follows 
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
    
    # Check all samples for violations
    violations = []
    
    print("Checking all samples for rule violations...")
    
    # Check first 1000 samples (for performance)
    check_limit = min(1000, len(dataset))
    
    for i in range(check_limit):
        rectangles, overlap_idx = dataset[i]
        anchor_rect = rectangles[0]
        candidate_rects = rectangles[1:]
        
        # Find all overlapping candidates
        overlapping_indices = []
        for j, rect in enumerate(candidate_rects):
            iou = calculate_iou(anchor_rect, rect)
            if iou > 0.1:
                overlapping_indices.append(j)
        
        # Check if exactly one overlaps
        if len(overlapping_indices) != 1:
            violations.append({
                'index': i,
                'overlap_count': len(overlapping_indices),
                'overlap_indices': overlapping_indices,
                'expected_overlap_idx': overlap_idx,
                'rectangles': rectangles
            })
    
    print(f"\nDiagnostic Results:")
    print(f"Total samples checked: {check_limit}")
    print(f"Violations found: {len(violations)}")
    
    if violations:
        print("\nFirst few violations:")
        for violation in violations[:5]:
            print(f"Sample {violation['index']}:")
            print(f"  Overlap count: {violation['overlap_count']}")
            print(f"  Overlapping indices: {violation['overlap_indices']}")
            print(f"  Expected overlap index: {violation['expected_overlap_idx']}")
            print()
    else:
        print("No violations found in first 1000 samples - all follow the rule!")
        
        # Verify that the overlap index corresponds to actual overlap
        print("\nVerifying overlap index consistency...")
        inconsistent = []
        
        for i in range(check_limit):
            rectangles, overlap_idx = dataset[i]
            anchor_rect = rectangles[0]
            candidate_rects = rectangles[1:]
            
            # Find all overlapping candidates
            overlapping_indices = []
            for j, rect in enumerate(candidate_rects):
                iou = calculate_iou(anchor_rect, rect)
                if iou > 0.1:
                    overlapping_indices.append(j)
            
            # Verify that the stored overlap index matches actual overlap
            if len(overlapping_indices) == 1:
                # Convert to 1-based indexing
                expected_idx = overlapping_indices[0] + 1
                if expected_idx != overlap_idx:
                    inconsistent.append({
                        'index': i,
                        'stored_idx': overlap_idx,
                        'expected_idx': expected_idx,
                        'overlap_indices': overlapping_indices
                    })
        
        if inconsistent:
            print(f"Found {len(inconsistent)} inconsistent samples:")
            for item in inconsistent[:5]:
                print(f"  Sample {item['index']}: Stored={item['stored_idx']}, Expected={item['expected_idx']}")
        else:
            print("All samples have consistent overlap indices!")

if __name__ == "__main__":
    deep_diagnostic()
