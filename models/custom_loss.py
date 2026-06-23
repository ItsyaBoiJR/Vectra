import torch
import torch.nn as nn
from physics.kinematics import EnginePhysics

class PINNLoss(nn.Module):
    """
    Custom Loss function that combines Data-driven MSE and Physics-based boundary loss.
    """
    def __init__(self, physics_model: EnginePhysics, physics_weight: float = 1.0):
        super(PINNLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.physics_model = physics_model
        self.physics_weight = physics_weight

    def forward(self, t: torch.Tensor, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute total loss.
        
        Args:
            t: Time tensor, shape (N, 1)
            predictions: Model predictions [Temp, Vib, Pres], shape (N, 3)
            targets: Actual sensor data, shape (N, 3)
            
        Returns:
            Total loss (scalar)
        """
        # 1. Data Loss (MSE between predictions and actual sensor data)
        data_loss = self.mse_loss(predictions, targets)
        
        # 2. Physics Loss (Enforce ODEs on predictions)
        # Extract temperature predictions (index 0)
        temp_pred = predictions[:, 0:1]
        
        # Compute thermodynamics residual
        residual = self.physics_model.thermodynamics_residual(t, temp_pred)
        
        # Physics loss is the MSE of the residual (aiming for 0)
        physics_loss = torch.mean(residual ** 2)
        
        # Total Loss
        total_loss = data_loss + self.physics_weight * physics_loss
        return total_loss
