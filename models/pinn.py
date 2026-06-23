import torch
import torch.nn as nn
import os

class DigitalTwinPINN(nn.Module):
    """
    Physics-Informed Neural Network architecture for the aviation engine.
    
    Maps time (t) to predicted state variables (Temperature, Vibration, Pressure).
    """
    def __init__(self):
        super(DigitalTwinPINN, self).__init__()
        
        # Load hyperparameters from environment
        hidden_layers = int(os.getenv("HIDDEN_LAYERS", "4"))
        hidden_neurons = int(os.getenv("HIDDEN_NEURONS", "64"))
        
        # Input layer (Time t)
        layers = [nn.Linear(1, hidden_neurons), nn.Tanh()]
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_neurons, hidden_neurons))
            layers.append(nn.Tanh())
            
        # Output layer (Temp, Vibration, Pressure)
        layers.append(nn.Linear(hidden_neurons, 3))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            t: Input time tensor, shape (N, 1)
            
        Returns:
            Output tensor of predictions, shape (N, 3) 
            [Temperature, Vibration, Pressure]
        """
        return self.network(t)
