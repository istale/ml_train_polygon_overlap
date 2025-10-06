import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List
import pickle

def calculate_iou(rect1: Tuple[float, float, float, float], 
                  rect2: Tuple[float, float, float, float]) -> float:
    """
    Calculate Intersection over Union (IoU) of two rectangles.
    
    Args:
        rect1: Tuple of (x1, y1, x2, y2)
        rect2: Tuple of (x1, y1, x2, y2)
        
    Returns:
        IoU value between 0 and 1
    """
    # Calculate intersection area
    x1_inter = max(rect1[0], rect2[0])
    y1_inter = max(rect1[1], rect2[1])
    x2_inter = min(rect1[2], rect2[2])
    y2_inter = min(rect1[3], rect2[3])
    
    if x1_inter >= x2_inter or y1_inter >= y2_inter:
        return 0.0
    
    intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Calculate union area
    area1 = (rect1[2] - rect1[0]) * (rect1[3] - rect1[1])
    area2 = (rect2[2] - rect2[0]) * (rect2[3] - rect2[1])
    union_area = area1 + area2 - intersection_area
    
    return intersection_area / union_area if union_area > 0 else 0.0

def generate_random_rectangles(num_candidates: int, 
                              min_coord: float = 0.0,
                              max_coord: float = 100.0) -> List[Tuple[float, float, float, float]]:
    """
    Generate random rectangles with coordinates in range [min_coord, max_coord].
    
    Args:
        num_candidates: Number of candidate rectangles to generate
        min_coord: Minimum coordinate value
        max_coord: Maximum coordinate value
        
    Returns:
        List of rectangles as (x1, y1, x2, y2) tuples
    """
    rectangles = []
    for _ in range(num_candidates + 1):  # +1 for anchor rectangle
        x1 = np.random.uniform(min_coord, max_coord)
        y1 = np.random.uniform(min_coord, max_coord)
        # Ensure x2 > x1 and y2 > y1 to make valid rectangles
        x2 = np.random.uniform(x1 + 1, max_coord)
        y2 = np.random.uniform(y1 + 1, max_coord)
        rectangles.append((x1, y1, x2, y2))
    
    return rectangles

def find_overlapping_candidate(anchor_rect: Tuple[float, float, float, float],
                              candidate_rects: List[Tuple[float, float, float, float]]) -> int:
    """
    Find which candidate rectangle overlaps with the anchor.
    
    Args:
        anchor_rect: Anchor rectangle (x1, y1, x2, y2)
        candidate_rects: List of candidate rectangles
        
    Returns:
        Index of overlapping candidate (0-based), or -1 if no overlap
    """
    for i, rect in enumerate(candidate_rects):
        iou = calculate_iou(anchor_rect, rect)
        # Consider rectangles overlapping if IoU > 0.1 (adjustable threshold)
        if iou > 0.1:
            return i
    return -1  # No overlap

def generate_dataset_with_unique_overlap(num_candidates: int, size: int, 
                                       min_coord: float = 0.0, max_coord: float = 100.0) -> List[Tuple[List[Tuple[float, float, float, float]], int]]:
    """
    Generate a dataset where each sample has exactly one candidate that overlaps with the anchor.
    
    Args:
        num_candidates: Number of candidate rectangles
        size: Number of samples in the dataset
        min_coord: Minimum coordinate value
        max_coord: Maximum coordinate value
        
    Returns:
        List of tuples (rectangles_list, overlap_index) where rectangles_list contains
        [anchor_rect, candidate1, candidate2, ...] and overlap_index is 1-based index of 
        the overlapping candidate (0 if no overlap)
    """
    dataset = []
    
    for _ in range(size):
        # Keep generating until we get a valid sample with exactly one overlap
        while True:
            # Generate random rectangles
            rectangles = generate_random_rectangles(num_candidates, min_coord, max_coord)
            
            # Anchor is the first rectangle
            anchor_rect = rectangles[0]
            candidate_rects = rectangles[1:]
            
            # Find all overlapping candidates
            overlapping_indices = []
            for i, rect in enumerate(candidate_rects):
                iou = calculate_iou(anchor_rect, rect)
                if iou > 0.1:
                    overlapping_indices.append(i)
            
            # If we have exactly one overlap, we're done
            if len(overlapping_indices) == 1:
                # Create label: 0 if no overlap, otherwise index + 1 (1-based)
                overlap_idx = overlapping_indices[0] + 1  # Convert to 1-based indexing
                dataset.append((rectangles, overlap_idx))
                break
            # If we have 0 overlaps or more than 1 overlap, generate new rectangles
    
    return dataset

def save_dataset_to_file(dataset: List[Tuple[List[Tuple[float, float, float, float]], int]], 
                        filename: str = "train_data"):
    """
    Save the dataset to a file using pickle.
    
    Args:
        dataset: The dataset to save
        filename: Name of the file to save (without extension)
    """
    with open(f"{filename}.pkl", "wb") as f:
        pickle.dump(dataset, f)
    print(f"Dataset saved to {filename}.pkl")

class RectangleOverlapDataset(Dataset):
    """
    Dataset for rectangle overlap detection task.
    """
    
    def __init__(self, num_candidates: int, size: int, min_coord: float = 0.0, max_coord: float = 100.0):
        """
        Args:
            num_candidates: Number of candidate rectangles
            size: Number of samples in the dataset
            min_coord: Minimum coordinate value
            max_coord: Maximum coordinate value
        """
        self.num_candidates = num_candidates
        self.size = size
        self.min_coord = min_coord
        self.max_coord = max_coord
        # Generate dataset with exactly one overlap per sample
        self.dataset = generate_dataset_with_unique_overlap(num_candidates, size, min_coord, max_coord)
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a single sample.
        
        Returns:
            Tuple of (input_tensor, label_tensor)
            - input_tensor: Flattened coordinates [4 * (num_candidates + 1)]
            - label_tensor: Index of overlapping candidate (0 = no overlap, 1..N = candidate index)
        """
        rectangles, overlap_idx = self.dataset[idx]
        
        # Flatten coordinates to create input tensor
        flattened_coords = []
        for rect in rectangles:
            flattened_coords.extend(rect)
        
        input_tensor = torch.tensor(flattened_coords, dtype=torch.float32)
        label_tensor = torch.tensor(overlap_idx, dtype=torch.long)
        
        return input_tensor, label_tensor

def create_dataloaders(num_candidates: int, batch_size: int = 32, 
                      train_size: int = 10000, val_size: int = 2000, 
                      test_size: int = 2000) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        num_candidates: Number of candidate rectangles
        batch_size: Batch size for dataloaders
        train_size: Size of training dataset
        val_size: Size of validation dataset  
        test_size: Size of test dataset
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = RectangleOverlapDataset(num_candidates, train_size)
    val_dataset = RectangleOverlapDataset(num_candidates, val_size)
    test_dataset = RectangleOverlapDataset(num_candidates, test_size)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

# Example usage
if __name__ == "__main__":
    # Create dataset
    dataset = RectangleOverlapDataset(num_candidates=3, size=10)
    
    # Test dataset
    for i in range(3):
        input_tensor, label = dataset[i]
        print(f"Sample {i}:")
        print(f"  Input shape: {input_tensor.shape}")
        print(f"  Label: {label}")
        print(f"  Input values: {input_tensor[:8]}...")  # Show first 8 coordinates
        print()
