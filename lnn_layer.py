import torch
import torch.nn as nn
import unittest

class LiquidLayer(nn.Module):
    """
    A minimal, educational implementation of a Liquid Time-Constant (LTC) step.
    This layer maps continuous ODE representations to discrete sequence processing steps
    using robust numerical solving (Euler).
    
    References:
    - Liquid Time-constant Networks (Hasani et al., 2021)
    """
    def __init__(self, input_size: int, state_size: int, dt: float = 0.1):
        super().__init__()
        self.input_size = input_size
        self.state_size = state_size
        self.dt = dt
        
        # Linear layer to compute the time-constant network's input
        # maps [x(t), I(t)] to the state dimensions
        self.fc = nn.Linear(input_size + state_size, state_size)
        
        # A steady-state parameter (bias-like)
        self.A = nn.Parameter(torch.randn(state_size))
        
        # Base time-constant parameter
        self.tau = nn.Parameter(torch.ones(state_size))
        
    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor at time t (batch_size, input_size).
            state: Hidden state tensor at time t (batch_size, state_size).
        Returns:
            The newly evaluated hidden state at time t + dt.
        """
        # Concatenate input and state
        combined = torch.cat([x, state], dim=1)
        
        # f is the output of our non-linear neural network, squished between 0 and 1
        # This acts as the state-dependent activation that modulates the time-constant
        f = torch.sigmoid(self.fc(combined))
        
        # Calculate dynamic time constant: tau_sys = tau / (1 + tau * f)
        # We ensure tau is strictly positive using softplus
        tau_val = nn.functional.softplus(self.tau)
        tau_sys = tau_val / (1.0 + tau_val * f)
        
        # Compute the continuous derivative: dx/dt = - (x / tau_sys) + A * f
        dx_dt = - (state / tau_sys) + self.A * f
        
        # Discrete Euler integration step
        new_state = state + self.dt * dx_dt
        
        return new_state

class TestLiquidLayer(unittest.TestCase):
    def test_layer_initialization(self):
        layer = LiquidLayer(10, 20)
        self.assertEqual(layer.input_size, 10)
        self.assertEqual(layer.state_size, 20)
        
    def test_forward_pass(self):
        layer = LiquidLayer(10, 20)
        x = torch.randn(32, 10)
        state = torch.randn(32, 20)
        new_state = layer(x, state)
        self.assertEqual(new_state.shape, (32, 20))

if __name__ == "__main__":
    unittest.main()
