# Mixture-of-Experts (MoE) Implementation in PyTorch

A comprehensive PyTorch implementation of Mixture-of-Experts architectures for large language models. This repository includes three MoE variants: Basic MoE, Sparse MoE, and Shared Expert Sparse MoE, designed for both single-device and distributed computing environments.

---

**Mixture-of-Experts**

## Table of Contents

- [Overview](#overview)
- [Architecture Diagrams](#architecture-diagrams)
- [MoE Variants](#moe-variants)
  - [Basic MoE](#1-basic-moe)
  - [Sparse MoE for LLMs](#2-sparse-moe-for-llms)
  - [Shared Expert Sparse MoE](#3-shared-expert-sparse-moe)
- [Key Concepts](#key-concepts)
  - [Dynamic Routing](#dynamic-routing)
  - [Load Balancing](#load-balancing)
  - [Capacity Control](#capacity-control)
- [Implementation Details](#implementation-details)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Training Pipeline](#training-pipeline)

---

## Overview

Mixture-of-Experts is a neural network architecture that enhances model capacity by employing multiple specialized sub-networks called "experts." Instead of activating all parameters for every input, MoE selectively routes inputs to the most relevant experts, enabling efficient scaling to very large models without proportional increases in computational cost.

### Key Features

- Three MoE architectures with increasing complexity
- Token-level dynamic routing for LLM applications
- Built-in load balancing and capacity control
- Support for single-device and multi-device distributed training
- Efficient tensor operations with PyTorch
- Comprehensive auxiliary loss functions

---

## Architecture Diagrams

### Overall MoE Architecture Flow

```mermaid
flowchart TD
    A[Input Data] --> B[Router/Gate Network]
    B --> C{Routing Decision}
    C -->|Top-k Selection| D[Expert 1]
    C -->|Top-k Selection| E[Expert 2]
    C -->|Top-k Selection| F[Expert N]
    D --> G[Expert Outputs]
    E --> G
    F --> G
    G --> H[Weighted Aggregation]
    H --> I[Final Output]
    
    J[Load Balancing Loss] -.-> B
    J -.-> K[Update Router Weights]
    K -.-> B
```

### 1. Basic MoE Architecture

The Basic MoE routes entire batches to experts using a learned gating mechanism.

```mermaid
graph TD
    subgraph Input
        A[Batch Input<br/>shape: batch_size × feature_dim]
    end
    
    subgraph Routing
        B[Gate Layer<br/>Linear Layer]
        B --> C[Softmax]
        C --> D[Expert Weights<br/>shape: batch_size × num_experts]
    end
    
    subgraph Experts
        E1[Expert 1]
        E2[Expert 2]
        E3[Expert N]
        A --> E1
        A --> E2
        A --> E3
        E1 --> F1[Output 1]
        E2 --> F2[Output 2]
        E3 --> FN[Output N]
    end
    
    subgraph Aggregation
        F1 --> G[Concatenate Expert Outputs<br/>shape: batch_size × num_experts × feature_out]
        F2 --> G
        FN --> G
        D --> H[Weighted Sum<br/>batch_size × 1 × feature_out]
        G --> H
        H --> I[Squeeze<br/>batch_size × feature_out]
    end
    
    I --> J[Final Output]
```

**Characteristics:**
- Batch-level routing: all samples in a batch use the same expert weighting
- Simple weighted aggregation of expert outputs
- Low computational overhead
- Best for introductory experiments and small-scale models

### 2. Sparse MoE Architecture

Sparse MoE performs token-level routing, ideal for LLMs with long sequences.

```mermaid
graph TD
    subgraph Input
        A[Input Tensor<br/>shape: batch × seq_len × hidden_dim]
        A --> B[Flatten<br/>batch*seq_len × hidden_dim]
    end
    
    subgraph Router
        C[Gate Layer<br/>Linear → hidden_dim × num_experts]
        C --> D[Softmax]
        D --> E[Top-k Selection<br/>k=2 by default]
        E --> F[Router Weights<br/>batch*seq_len × k]
        E --> G[Expert Indices<br/>batch*seq_len × k]
        E --> H[Expert Mask<br/>num_experts × k × batch*seq_len]
    end
    
    subgraph ExpertProcessing
        I[For each expert_idx in range num_experts]
        I --> J[Get mask for current expert]
        J --> K[Find selected tokens]
        K --> L[Apply expert to selected tokens]
        L --> M[Multiply by router weights]
        M --> N[Add to final hidden states]
        N --> O[Aggregate all expert outputs]
    end
    
    subgraph Output
        O --> P[Reshape<br/>batch × seq_len × hidden_dim]
        P --> Q[Final Hidden States]
    end
    
    B --> C
    F --> L
    H --> J
```

**Key Mechanisms:**

1. **Token-Level Routing**: Each token independently selects its top-k experts
2. **One-Hot Encoding**: Expert indices converted to binary masks for efficient dispatch
3. **Index-Based Aggregation**: Outputs accumulated using tensor indexing
4. **Sparse Activation**: Only k experts activated per token, reducing computation

**Example Flow:**
```python
# Input: batch_size=2, seq_len=4, hidden_dim=16
# Top-k=2, num_experts=4
# Token routing:
#   Token 0 → Expert 0 (weight 0.7), Expert 2 (weight 0.3)
#   Token 1 → Expert 1 (weight 0.8), Expert 3 (weight 0.2)
#   ... (each token gets independent routing)
```

### 3. Shared Expert Sparse MoE Architecture

Inspired by DeepSeek, this variant combines sparse routing with shared experts.

```mermaid
graph TD
    subgraph Input
        A[Input Tensor<br/>batch × seq_len × hidden_dim]
    end
    
    subgraph SparseMoEPath
        A --> B[Sparse MoE Module]
        B --> C[Sparse MoE Output<br/>Specialized processing]
    end
    
    subgraph SharedExpertsPath
        A --> D[Shared Expert 1]
        A --> E[Shared Expert 2]
        A --> F[Shared Expert N]
        D --> G[Output 1]
        E --> H[Output 2]
        F --> I[Output N]
        G --> J[Sum All Shared Outputs]
        H --> J
        I --> J
        J --> K[Shared Experts Output<br/>Global patterns]
    end
    
    subgraph ResidualConnection
        B --> L[Router Logits<br/>Optional residual]
    end
    
    subgraph FinalAggregation
        C --> M[Final Output]
        K --> M
        L --> M
        M --> N[batch × seq_len × hidden_dim]
    end
    
    N --> O[Enhanced Representation]
```

**Advantages:**
- **Specialization**: Sparse MoE handles token-specific patterns
- **Generalization**: Shared experts capture global knowledge
- **Capacity**: Increased representational power without excessive parameters
- **Stability**: Shared experts provide stable gradients during training

---

## MoE Variants

### 1. Basic MoE

The simplest MoE implementation suitable for understanding core concepts.

**Implementation:** `BasicMOE` class in `models.py`

```python
class BasicMOE(nn.Module):
    def __init__(self, feature_in, feature_out, expert_number):
        self.experts = nn.ModuleList([
            BasicExpert(feature_in, feature_out) 
            for _ in range(expert_number)
        ])
        self.gate = nn.Linear(feature_in, expert_number)
    
    def forward(self, x):
        expert_weights = self.gate(x)  # Get expert weights
        expert_outputs = [expert(x) for expert in self.experts]
        output = weighted_sum(expert_outputs, expert_weights)
        return output
```

**Use Cases:**
- Initial experiments with MoE concepts
- Small-scale models with limited data
- Understanding routing mechanisms

### 2. Sparse MoE for LLMs

Token-level routing implementation optimized for sequence modeling.

**Implementation:** `SparseMOE` class in `models.py`

**Key Components:**

1. **MOERouter**: Handles expert selection
2. **Expert Processing**: Independent feed-forward networks
3. **Token Dispatch**: Efficient tensor operations for routing

```python
class SparseMOE(nn.Module):
    def __init__(self, config):
        self.experts = nn.ModuleList([...])
        self.router = MOERouter(hidden_dim, num_experts, top_k)
    
    def forward(self, x):
        # x: batch × seq_len × hidden_dim
        hidden_states = x.view(-1, hidden_dim)  # Flatten tokens
        router_logits, router_weights, selected_experts, expert_mask = \
            self.router(hidden_states)
        
        # Process each expert
        for expert_idx in range(num_experts):
            # Find tokens assigned to this expert
            idx, top_x = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[top_x]
            
            # Apply expert with routing weights
            expert_output = self.experts[expert_idx](current_state)
            weighted_output = expert_output * router_weights[top_x, idx]
            
            # Accumulate results
            final_hidden_states.index_add_(0, top_x, weighted_output)
        
        return final_hidden_states.reshape(batch, seq_len, hidden_dim)
```

**Optimizations:**
- Batched expert processing
- Index-based aggregation (no loop over tokens)
- Memory-efficient tensor operations

### 3. Shared Expert Sparse MoE

Advanced architecture combining sparse and shared experts.

**Implementation:** `ShareExpertMOE` class in `models.py`

```python
class ShareExpertMOE(nn.Module):
    def __init__(self, config):
        self.moe_model = SparseMOE(config)
        self.shared_experts = nn.ModuleList([
            BasicExpert(hidden_dim, hidden_dim) 
            for _ in range(shared_experts_number)
        ])
    
    def forward(self, x):
        # Sparse MoE for specialized processing
        sparse_moe_out, router_logits = self.moe_model(x)
        
        # Shared experts for global patterns
        shared_experts_out = [
            expert(x) for expert in self.shared_experts
        ]
        shared_experts_out = torch.stack(shared_experts_out).sum(dim=0)
        
        return sparse_moe_out + shared_experts_out, router_logits
```

**Design Rationale:**
- Shared experts act as a "common knowledge" base
- Reduces routing overhead for frequently used patterns
- Improves training stability with diverse token distributions

---

## Key Concepts

### Dynamic Routing

The routing mechanism learns to select the most appropriate experts for each input.

```mermaid
graph LR
    A[Input Features] --> B[Gate Network]
    B --> C[Compute Scores]
    C --> D[Apply Softmax]
    D --> E[Select Top-k Experts]
    E --> F[Routing Weights]
    F --> G[Dispatch to Experts]
```

**Routing Algorithm:**

1. **Score Computation**: Gate layer computes scores for each expert
   ```python
   scores = gate_layer(input)  # shape: batch × num_experts
   ```

2. **Probability Distribution**: Convert scores to probabilities
   ```python
   probs = softmax(scores, dim=-1)
   ```

3. **Expert Selection**: Choose top-k experts
   ```python
   weights, indices = topk(probs, k=top_k)
   ```

4. **Weight Normalization**: Normalize selected weights
   ```python
   weights = weights / weights.sum(dim=-1, keepdim=True)
   ```

### Load Balancing

Ensures even distribution of computational load across all experts to prevent expert collapse.

**Load Balancing Loss Components:**

1. **Auxiliary Loss**: Encourages uniform expert usage
   ```python
   expected_load = 1 / num_experts
   actual_load = mask.mean(dim=0)
   aux_loss = sum(actual_load * probs.mean(dim=0)) * num_experts
   ```

2. **Z-Loss**: Penalizes extreme router logits
   ```python
   z_loss = mean(square(router_logits))
   ```

3. **Importance Loss**: Measures variance in expert importance
   ```python
   importance = probs.sum(dim=0)
   importance_loss = variance(importance) / (num_experts ** 2)
   ```

**Load Balancing Flow:**

```mermaid
graph TD
    A[Expert Usage] --> B[Compute Statistics]
    B --> C{Is Load Balanced?}
    C -->|Yes| D[No Penalty]
    C -->|No| E[Compute Auxiliary Loss]
    E --> F[Update Router Weights]
    F --> G[Improve Balance]
```

### Capacity Control

Limits the maximum number of tokens each expert can process per batch.

```mermaid
graph TD
    A[Tokens Assigned to Expert] --> B{Count > Capacity?}
    B -->|No| C[Process All Tokens]
    B -->|Yes| D[Select First Capacity Tokens]
    D --> E[Drop Excess Tokens]
    E --> F[Process Selected Tokens]
    C --> G[Expert Output]
    F --> G
```

**Implementation:**

```python
expert_capacity = int(capacity_factor * batch_size / (top_k * num_devices))

if len(expert_samples) > expert_capacity:
    expert_samples = expert_samples[:expert_capacity]
    expert_weights = expert_weights[:expert_capacity]
```

**Benefits:**
- Prevents expert overload
- Ensures predictable memory usage
- Maintains training stability

---

## Implementation Details

### Training Components

#### Expert Networks

Each expert is a feed-forward neural network:

```python
class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )
```

**Design Choices:**
- Hidden layer size: 2-4x input dimension
- Activation: GELU (standard for Transformers)
- Output: Same dimension as input for residual connections

#### Training Loss Function

```python
def switch_load_balancing_loss(router_logits, num_experts):
    # Compute auxiliary loss
    router_probs = softmax(router_logits)
    _, selected_experts = topk(router_probs, k=2)
    mask = one_hot(selected_experts, num_experts)
    actual_load = mask.mean(dim=0)
    aux_loss = sum(actual_load * router_probs.mean(0)) * num_experts
    
    # Compute z-loss
    z_loss = mean(square(router_logits))
    
    # Combine losses
    total_loss = aux_loss + 0.001 * z_loss
    return total_loss
```

#### Complete Training Loop

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        output, router_logits = model(input)
        
        # Compute losses
        mse_loss = F.mse_loss(output, target)
        aux_loss = switch_load_balancing_loss(router_logits, num_experts)
        total_loss = mse_loss + 0.01 * aux_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Monitor
        print(f"Loss: {total_loss.item():.4f}")
```

---

## Quick Start

### Installation

```bash
# Create virtual environment
uv venv

# Activate (Windows)
.venv\Scripts\activate

# Install PyTorch
uv pip install torch
```

### Running the Code

```bash
# Run all MoE variants and tests
python models.py

# Run single-device version
python single_device.py

# Run distributed version (requires 8 GPUs)
python distributed.py
```

### Example Output

```
# Basic MoE
tensor([[0.1050, 0.3600, 0.3340],
        [0.0874, 0.4983, 0.4144]])

# Sparse MoE
torch.Size([2, 4, 16]) torch.Size([8, 2])

# Training Progress
Batch 0, Loss: 1.8449 (MSE: 1.8246, Aux: 2.0377)
Batch 10, Loss: 1.6927 (MSE: 1.6724, Aux: 2.0303)
Batch 90, Loss: 1.0975 (MSE: 1.0772, Aux: 2.0339)
```

---

## Project Structure

```
moe-pytorch/
│
├── models.py              # Core implementations
│   ├── BasicMOE           # Batch-level MoE
│   ├── SparseMOE          # Token-level sparse MoE
│   ├── ShareExpertMOE     # Shared expert variant
│   └── Training functions
│
├── single_device.py       # Single-device implementation
│   ├── Expert class
│   ├── MoE class
│   └── Capacity control
│
├── distributed.py         # Distributed implementation
│   ├── Expert parallelism
│   ├── Multi-GPU support
│   └── DistributedDataParallel
│
└── README.md              # This file
```

---

## Training Pipeline

```mermaid
graph TD
    subgraph Setup
        A[Initialize Model] --> B[Load Data]
        B --> C[Setup Optimizer]
    end
    
    subgraph TrainingLoop
        D[Forward Pass] --> E[Compute Expert Selection]
        E --> F[Route to Experts]
        F --> G[Expert Computation]
        G --> H[Aggregate Outputs]
        H --> I[Compute Losses]
        I --> J[MSE Loss]
        I --> K[Load Balancing Loss]
        I --> L[Z-Loss]
    end
    
    subgraph Optimization
        J --> M[Total Loss]
        K --> M
        L --> M
        M --> N[Backward Pass]
        N --> O[Update Weights]
    end
    
    subgraph Monitoring
        O --> P[Log Metrics]
        P --> Q[Check Convergence]
        Q -->|Not Converged| D
        Q -->|Converged| R[Save Model]
    end
    
    C --> D
```

### Hyperparameters

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| `hidden_dim` | Hidden dimension | 32-512 |
| `num_experts` | Number of experts | 2-16 |
| `top_k` | Experts per token | 2-4 |
| `expert_capacity` | Tokens per expert | 32-128 |
| `capacity_factor` | Capacity multiplier | 1.2-2.0 |
| `lr` | Learning rate | 1e-4 to 1e-3 |
| `aux_loss_weight` | Load balancing weight | 0.01-0.1 |

---

## File-Specific Implementations

### single_device.py: Single-Device MoE

Designed for development and testing on a single device (CPU/NPU).

**Features:**
- Simple routing with top-k selection
- Built-in capacity control
- Auxiliary loss for load balancing
- Easy to debug and modify

**Key Function:**

```python
def forward(self, x):
    # Compute routing probabilities
    logits = self.gate(x)
    probs = softmax(logits)
    topk_probs, topk_indices = topk(probs, k=self.top_k)
    
    # Compute auxiliary loss (during training)
    if self.training:
        importance_loss = compute_importance_loss(probs)
        load_balance_loss = compute_load_balance_loss(probs, mask)
        aux_loss = importance_loss + load_balance_loss
    
    # Route to experts with capacity control
    for expert_idx in range(self.num_experts):
        if len(expert_samples) > self.expert_capacity:
            expert_samples = expert_samples[:self.expert_capacity]
        
        expert_output = self.experts[expert_idx](expert_input)
        weighted_output = expert_output * expert_weights
        
        outputs.index_add_(0, expert_samples, weighted_output)
    
    return outputs, aux_loss
```

### distributed.py: Distributed MoE

Multi-GPU implementation using PyTorch DistributedDataParallel.

**Features:**
- Each expert on separate GPU
- Global load balancing with `dist.all_reduce`
- Distributed data sampling
- Inter-device communication

**Distributed Setup:**

```python
def train(rank, world_size):
    # Initialize process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    # Create model with expert parallelism
    model = MoEEP(...).to(rank)
    model = DDP(model, device_ids=[rank])
    
    # Distributed training loop
    for x, y in dataloader:
        outputs, aux_loss = model(x)
        loss = main_loss + 0.2 * aux_loss
        loss.backward()
        optimizer.step()
```

---

## Technical Considerations

### Memory Optimization

1. **Expert Capacity**: Limits memory per expert
2. **Gradient Checkpointing**: Trade compute for memory
3. **Mixed Precision**: Use FP16/FP8 where possible
4. **Batch Size Tuning**: Balance throughput and memory

### Performance Tips

1. **Expert Count**: More experts = more specialization
2. **Top-k Selection**: Higher k = more compute, better quality
3. **Capacity Factor**: Too low = dropped tokens, too high = wasted compute
4. **Loss Weighting**: Balance main task vs load balancing

### Common Issues

| Issue | Solution |
|-------|----------|
| Expert collapse | Increase aux_loss_weight |
| Memory overflow | Decrease expert_capacity or batch_size |
| Slow training | Reduce num_experts or use distributed version |
| Poor convergence | Adjust lr, increase aux_loss_weight |

---

## References

- Switch Transformer: https://arxiv.org/abs/2101.03961
- Mixtral of Experts: https://arxiv.org/abs/2401.04088
- DeepSeek-V2: https://arxiv.org/abs/2405.04434
- GShard: https://arxiv.org/abs/2006.16668

---

## License

This implementation is provided for research and educational purposes.
