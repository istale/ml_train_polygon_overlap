import torch
import torch.nn as nn
import torch.nn.functional as F

class RectangleOverlapModel(nn.Module):
    def __init__(self, num_candidates, hidden_dim=64):
        """
        Simplified rectangle overlap detection model
        
        Args:
            num_candidates: Number of candidate rectangles
        """
        super(RectangleOverlapModel, self).__init__()
        
        # Simplified architecture - just a few layers
        input_dim = 4 * (num_candidates + 1)  # 4 coordinates per rectangle
        
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim // 2) 
        self.output_layer = nn.Linear(hidden_dim // 2, num_candidates + 1)
        
        # Add batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape [batch_size, 4 * (num_candidates + 1)]
            
        Returns:
            Output tensor of shape [batch_size, num_candidates + 1]
        """
        # First layer with batch norm and ReLU
        x = self.layer1(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        # Second layer with batch norm and ReLU
        x = self.layer2(x)
        x = self.bn2(x)
        x = F.relu(x)
        
        # Output layer (no softmax here, CrossEntropyLoss expects raw logits)
        output = self.output_layer(x)
        return output  # Return raw logits, not softmax

# Example usage function
def create_model(num_candidates):
    """Create and return a model instance"""
    model = RectangleOverlapModel(num_candidates)
    return model

if __name__ == "__main__":
    # Example usage
    model = create_model(num_candidates=3)
    print(model)
    
    # Test with sample input
    batch_size = 2
    sample_input = torch.randn(batch_size, 16)  # 4 * (3 + 1) = 16 features
    output = model(sample_input)
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output}")
