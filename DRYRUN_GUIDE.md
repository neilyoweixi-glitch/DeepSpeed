# DeepSpeed Dryrun Mode Guide

## Overview

DeepSpeed dryrun mode allows you to validate training scripts without actually launching CUDA kernels. This is useful for:
- Validating script correctness before running expensive training jobs
- Checking memory allocation patterns
- Debugging configuration issues
- Testing training scripts on systems without GPUs (with limited functionality)

## How It Works

In dryrun mode:
- **Memory allocation still occurs** - Tensors are allocated on device memory, allowing you to validate memory usage
- **Kernel launches are intercepted** - CUDA operations like `synchronize()`, stream operations, and event operations are intercepted and skipped
- **Forward/backward passes execute** - The computation graph is built, but actual kernel execution is skipped
- **Optimizer steps are skipped** - Weight updates don't occur

## Configuration

Enable dryrun mode by adding the following to your DeepSpeed configuration JSON:

```json
{
  "dryrun": {
    "enabled": true
  },
  "train_batch_size": 32,
  "train_micro_batch_size_per_gpu": 8,
  "gradient_accumulation_steps": 1,
  ...
}
```

Or via command line arguments if your script supports it:

```bash
deepspeed --deepspeed_config ds_config.json train.py
```

Where `ds_config.json` contains the dryrun configuration.

## Usage Example

```python
import deepspeed
import torch
import torch.nn as nn

# Define your model
model = nn.Sequential(
    nn.Linear(1000, 512),
    nn.ReLU(),
    nn.Linear(512, 10)
)

# DeepSpeed configuration with dryrun enabled
ds_config = {
    "dryrun": {
        "enabled": True
    },
    "train_batch_size": 32,
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4
        }
    }
}

# Initialize DeepSpeed engine
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    config=ds_config
)

# Create dummy input
input_data = torch.randn(8, 1000).to(model_engine.device)

# Forward pass (kernels will be intercepted in dryrun mode)
output = model_engine(input_data)

# Create dummy loss
loss = output.sum()

# Backward pass (kernels will be intercepted)
model_engine.backward(loss)

# Optimizer step (will be skipped in dryrun mode)
model_engine.step()

print("Dryrun validation complete!")
```

## What Gets Validated

Dryrun mode validates:
1. **Model initialization** - Ensures model can be initialized with DeepSpeed
2. **Memory allocation** - Verifies that tensors can be allocated on device
3. **Forward pass structure** - Validates the forward computation graph
4. **Backward pass structure** - Validates the backward computation graph
5. **Optimizer configuration** - Ensures optimizer is properly configured
6. **Gradient accumulation** - Validates gradient accumulation logic
7. **ZeRO configuration** - Validates ZeRO optimization setup (if enabled)

## Limitations

Dryrun mode has some limitations:
- **No actual computation** - Results from forward/backward passes are not meaningful
- **Limited error detection** - Some errors that only occur during actual kernel execution may not be caught
- **Communication operations** - Distributed communication operations may not be fully validated
- **Custom CUDA kernels** - Custom CUDA kernels may not be properly intercepted

## Implementation Details

The dryrun functionality consists of:

1. **Configuration parsing** (`deepspeed/runtime/config.py`)
   - Parses `dryrun.enabled` from config
   - Stores dryrun state in `DeepSpeedConfig`

2. **Dryrun utilities** (`deepspeed/runtime/dryrun_utils.py`)
   - `DryrunMode` class that patches PyTorch CUDA operations
   - Context manager for enabling/disabling dryrun mode
   - Tracks intercepted kernel launches

3. **Engine integration** (`deepspeed/runtime/engine.py`)
   - Enables dryrun mode during engine initialization
   - Wraps forward/backward passes with dryrun context
   - Provides `dryrun_enabled()` method

4. **Accelerator wrapper** (`deepspeed/accelerator/dryrun_accelerator.py`)
   - Wrapper around accelerators for intercepting operations
   - Can be used for more advanced dryrun scenarios

## Advanced Usage

### Programmatic Control

You can also enable/disable dryrun mode programmatically:

```python
from deepspeed.runtime.dryrun_utils import enable_dryrun, disable_dryrun, is_dryrun_enabled

# Enable dryrun
enable_dryrun()

# Check status
if is_dryrun_enabled():
    print("Dryrun mode is active")

# Disable dryrun
disable_dryrun()
```

### Context Manager

Use the context manager for temporary dryrun mode:

```python
from deepspeed.runtime.dryrun_utils import dryrun_context

# Enable dryrun for specific operations
with dryrun_context(enabled=True):
    loss = model(input)
    loss.backward()
```

## Troubleshooting

### Memory allocation errors
If you see memory allocation errors in dryrun mode, this indicates a real issue with your configuration. Dryrun mode still allocates memory, so these errors are valid.

### Kernel launch errors
If you see errors about kernel launches failing, this may be expected in dryrun mode as kernels are intercepted. However, if you see errors about missing CUDA devices, ensure CUDA is available even in dryrun mode.

### Configuration errors
If dryrun mode doesn't seem to be working, check:
1. The config JSON is properly formatted
2. `dryrun.enabled` is set to `true` (not `True` or `1`)
3. The config is being loaded correctly

## Future Enhancements

Potential future enhancements:
- More comprehensive kernel interception
- Better support for custom CUDA kernels
- Validation of distributed communication patterns
- Memory usage reporting in dryrun mode
- Performance estimation based on dryrun analysis
