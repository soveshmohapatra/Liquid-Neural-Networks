import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from typing import Tuple

from lnn_layer import LiquidLayer

def generate_chaotic_trajectory(length: int, batch_size: int = 32, noise_level: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates a noisy, chaotic time-series trajectory and splits into train/test sets.
    """
    # We generate a longer sequence to allow for a test split
    total_length = length + int(length * 0.5) 
    t = torch.linspace(0, 15 * torch.pi, total_length).unsqueeze(1).repeat(1, batch_size)
    
    # Base signal: combination of different frequencies
    signal = torch.sin(t) + 0.5 * torch.sin(3 * t + 1.0) + 0.2 * torch.cos(5 * t)
    
    # Target is the next step prediction
    Y_all = signal[1:]
    
    # Input is the current step with noise added
    noise = torch.randn_like(signal[:-1]) * noise_level
    X_all = signal[:-1] + noise
    
    # Split: first 'length' steps for training, remaining for testing
    split_idx = length
    X_train = X_all[:split_idx].unsqueeze(-1)
    Y_train = Y_all[:split_idx].unsqueeze(-1)
    X_test = X_all[split_idx:].unsqueeze(-1)
    Y_test = Y_all[split_idx:].unsqueeze(-1)
    
    return X_train, Y_train, X_test, Y_test


class LNNSequenceModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.lnn = LiquidLayer(input_size, hidden_size)
        self.out = nn.Linear(hidden_size, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (seq_len, batch_size, input_size)
        seq_len, batch_size, _ = x.shape
        state = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        outputs = []
        for t in range(seq_len):
            state = self.lnn(x[t], state)
            outputs.append(state)
            
        outputs = torch.stack(outputs, dim=0)
        return self.out(outputs)

class LSTMSequenceModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size)
        self.out = nn.Linear(hidden_size, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(x)
        return self.out(outputs)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_benchmark():
    """
    Trains and compares a standard PyTorch LSTM against our custom LiquidLayer
    on the generated chaotic trajectory to demonstrate parameter efficiency and generalization.
    Includes a train/test split.
    """
    print("Benchmarking LNN vs LSTM (with Train/Test Split)...\n")
    
    seq_len = 200
    batch_size = 64
    epochs = 1000
    lr = 0.01
    
    # Generate data
    X_train, Y_train, X_test, Y_test = generate_chaotic_trajectory(seq_len, batch_size)
    print(f"Train shapes: X={X_train.shape}, Y={Y_train.shape}")
    print(f"Test shapes: X={X_test.shape}, Y={Y_test.shape}")
    
    # We want to match parameter counts approximately or show LNN doing better with fewer
    lstm_hidden = 16
    lnn_hidden = 8
    
    lstm_model = LSTMSequenceModel(1, lstm_hidden)
    lnn_model = LNNSequenceModel(1, lnn_hidden)
    
    print(f"LSTM Parameters: {count_parameters(lstm_model)}")
    print(f"LNN Parameters:  {count_parameters(lnn_model)}\n")
    
    criterion = nn.MSELoss()
    lstm_opt = torch.optim.Adam(lstm_model.parameters(), lr=lr)
    lnn_opt = torch.optim.Adam(lnn_model.parameters(), lr=lr)
    
    lstm_train_losses = []
    lnn_train_losses = []
    lstm_test_losses = []
    lnn_test_losses = []
    
    print("Training and Evaluating Models...")
    for epoch in range(epochs):
        lstm_model.train()
        lnn_model.train()
        
        # LSTM Step
        lstm_opt.zero_grad()
        lstm_pred = lstm_model(X_train)
        lstm_train_loss = criterion(lstm_pred, Y_train)
        lstm_train_loss.backward()
        lstm_opt.step()
        lstm_train_losses.append(lstm_train_loss.item())
        
        # LNN Step
        lnn_opt.zero_grad()
        lnn_pred = lnn_model(X_train)
        lnn_train_loss = criterion(lnn_pred, Y_train)
        lnn_train_loss.backward()
        lnn_opt.step()
        lnn_train_losses.append(lnn_train_loss.item())
        
        # Evaluation Step
        lstm_model.eval()
        lnn_model.eval()
        with torch.no_grad():
            lstm_test_pred = lstm_model(X_test)
            lstm_test_loss = criterion(lstm_test_pred, Y_test)
            lstm_test_losses.append(lstm_test_loss.item())
            
            lnn_test_pred = lnn_model(X_test)
            lnn_test_loss = criterion(lnn_test_pred, Y_test)
            lnn_test_losses.append(lnn_test_loss.item())
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | LSTM Train: {lstm_train_loss.item():.4f} Test: {lstm_test_loss.item():.4f} | LNN Train: {lnn_train_loss.item():.4f} Test: {lnn_test_loss.item():.4f}")
            
    print("\nBenchmark Complete.")
    print(f"Final LSTM - Train Loss: {lstm_train_losses[-1]:.4f}, Test Loss: {lstm_test_losses[-1]:.4f}")
    print(f"Final LNN  - Train Loss: {lnn_train_losses[-1]:.4f}, Test Loss: {lnn_test_losses[-1]:.4f}")
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(lstm_train_losses, label='LSTM Train', linewidth=2, color='tab:blue')
    axes[0].plot(lnn_train_losses, label='LNN Train', linewidth=2, color='tab:orange')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(lstm_test_losses, label='LSTM Test', linewidth=2, color='tab:blue', linestyle='--')
    axes[1].plot(lnn_test_losses, label='LNN Test', linewidth=2, color='tab:orange', linestyle='--')
    axes[1].set_title('Testing/Generalization Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('LNN vs LSTM on Noisy Chaotic Trajectory', fontsize=16)
    plt.tight_layout()
    plt.savefig('lnn_vs_lstm_benchmark.png')
    print("Saved benchmark plot to 'lnn_vs_lstm_benchmark.png'")

    # Save results to a file for easy reading later
    with open("benchmark_results.txt", "w") as f:
        f.write(f"LSTM Parameters: {count_parameters(lstm_model)}\n")
        f.write(f"LNN Parameters: {count_parameters(lnn_model)}\n")
        f.write(f"Final LSTM Train Loss: {lstm_train_losses[-1]:.4f}\n")
        f.write(f"Final LSTM Test Loss: {lstm_test_losses[-1]:.4f}\n")
        f.write(f"Final LNN Train Loss: {lnn_train_losses[-1]:.4f}\n")
        f.write(f"Final LNN Test Loss: {lnn_test_losses[-1]:.4f}\n")
    
if __name__ == "__main__":
    run_benchmark()
