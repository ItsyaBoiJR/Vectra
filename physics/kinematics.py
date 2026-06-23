import torch
from typing import Tuple

class EnginePhysics:
    """
    Defines the Ordinary Differential Equations (ODEs) governing the engine's 
    thermodynamics and fluid dynamics.
    
    Currently implementing a simplified thermodynamics model (Newton's Law of Cooling
    with an internal heat source) to act as a constraint for the PINN.
    
    Equation: dT/dt = -k * (T - T_env) + Q_source
    Where:
        T is engine temperature
        k is cooling constant
        T_env is environmental temperature
        Q_source is internal heat generation rate
    """
    def __init__(self, k: float = 0.05, t_env: float = 20.0, q_source: float = 50.0):
        self.k = k
        self.t_env = t_env
        self.q_source = q_source

    def thermodynamics_residual(self, t: torch.Tensor, temp_pred: torch.Tensor) -> torch.Tensor:
        """
        Computes the physics residual for the thermodynamics ODE.
        
        Args:
            t: Time tensor, shape (N, 1)
            temp_pred: Predicted temperature tensor, shape (N, 1)
            
        Returns:
            Residual tensor, shape (N, 1). Should be close to 0 if physics is respected.
        """
        # Ensure gradients can be computed
        if not t.requires_grad:
            t.requires_grad = True
            
        # Compute derivative of temperature with respect to time (dT/dt)
        # using automatic differentiation
        dT_dt = torch.autograd.grad(
            outputs=temp_pred,
            inputs=t,
            grad_outputs=torch.ones_like(temp_pred),
            create_graph=True
        )[0]
        
        # Calculate theoretical derivative based on the ODE
        expected_dT_dt = -self.k * (temp_pred - self.t_env) + self.q_source
        
        # Residual is the difference between empirical derivative and theoretical
        residual = dT_dt - expected_dT_dt
        return residual
