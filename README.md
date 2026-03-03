# Deconstructing Liquid Neural Networks (LNNs) 🌊

*A "Build in Public" mini-series breaking down Liquid Neural Networks from continuous-time differential equations to pure PyTorch implementation.*

## Overview

Recurrent Neural Networks (RNNs) and standard continuous models often struggle with complex, noisy time-series data and require massive parameter counts to adapt to changing environments.

**Liquid Neural Networks (LNNs)** offer a radically different approach. Inspired by the neural structure of the wireworm *C. elegans*, LNNs are continuous-time recurrent neural networks where the hidden state equations actively respond and adapt to incoming data. They are remarkably parameter-efficient, robust to noise, and "liquid"—meaning their underlying mathematical behavior changes fluidly based on the input.

This repository is part of a "Build in Public" mini-series completely deconstructing LNNs and specifically, the Liquid Time-Constant (LTC) architecture.

### Series Outline
1. **Part 1**: The fundamental math (Neural ODEs and Liquid Time-Constants).
2. **Part 2**: Writing a Continuous-Time LNN layer in pure PyTorch.
3. **Part 3**: Benchmarking LNNs vs standard LSTMs on noisy time-series tasks.

## Code Structure

### `lnn_layer.py` (Part 2)
A minimal, educational Liquid Time-Constant (LTC) layer in pure PyTorch.

**Features:**
- Translates continuous ODE mathematics into a discrete ODE solver step.
- Implements dynamic time-constants that adapt based on the input sequence.

### `lnn_benchmark.py` (Part 3)
A script that empirically benchmarks our custom `LiquidLayer` against a standard PyTorch `nn.LSTM` on a noisy, complex time-series trajectory task.

## Quick Start

Run the benchmarking script directly to train the models and visualize the results:

```bash
python lnn_benchmark.py
```

## Articles and Posts
The detailed LaTeX write-ups and LinkedIn posts for the series are available locally in this repository. 

Follow along on [LinkedIn](https://www.linkedin.com/in/sovesh) for more architectures built from scratch!
