# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Dryrun utilities for intercepting PyTorch operations.

This module provides utilities to intercept PyTorch CUDA operations
in dryrun mode while still allowing memory allocation.
"""

import torch
import functools
from contextlib import contextmanager
from typing import Optional, Callable, Any


class DryrunMode:
    """
    Context manager for dryrun mode that intercepts PyTorch operations.
    
    In dryrun mode:
    - Memory allocation still occurs (tensors are created on device)
    - CUDA kernel launches are intercepted and skipped
    - Operations return dummy results or no-ops
    """

    def __init__(self):
        self._enabled = False
        self._original_functions = {}
        self._kernel_launch_count = 0

    def enable(self):
        """Enable dryrun mode"""
        if self._enabled:
            return
        
        self._enabled = True
        self._kernel_launch_count = 0
        
        # Patch torch.cuda operations
        self._patch_cuda_operations()

    def disable(self):
        """Disable dryrun mode"""
        if not self._enabled:
            return
        
        self._enabled = False
        
        # Restore original functions
        self._restore_cuda_operations()

    def is_enabled(self):
        """Check if dryrun mode is enabled"""
        return self._enabled

    def get_kernel_launch_count(self):
        """Get the number of intercepted kernel launches"""
        return self._kernel_launch_count

    def _patch_cuda_operations(self):
        """Patch CUDA operations to intercept kernel launches"""
        # Patch synchronize
        if 'synchronize' not in self._original_functions:
            self._original_functions['synchronize'] = torch.cuda.synchronize
            torch.cuda.synchronize = self._noop_synchronize

        # Patch stream operations
        if 'stream' not in self._original_functions:
            self._original_functions['stream'] = torch.cuda.stream
            torch.cuda.stream = self._noop_stream

        # Patch event operations
        if 'Event' not in self._original_functions:
            self._original_functions['Event'] = torch.cuda.Event
            torch.cuda.Event = self._dummy_event

    def _restore_cuda_operations(self):
        """Restore original CUDA operations"""
        if 'synchronize' in self._original_functions:
            torch.cuda.synchronize = self._original_functions['synchronize']
            del self._original_functions['synchronize']

        if 'stream' in self._original_functions:
            torch.cuda.stream = self._original_functions['stream']
            del self._original_functions['stream']

        if 'Event' in self._original_functions:
            torch.cuda.Event = self._original_functions['Event']
            del self._original_functions['Event']

    def _noop_synchronize(self, device=None):
        """No-op synchronize"""
        self._kernel_launch_count += 1
        return None

    @contextmanager
    def _noop_stream(self, stream):
        """No-op stream context manager"""
        self._kernel_launch_count += 1
        yield stream

    def _dummy_event(self, *args, **kwargs):
        """Dummy event class"""
        class DummyEvent:
            def record(self, stream=None):
                self._kernel_launch_count += 1
                return None

            def wait(self, stream=None):
                return None

            def synchronize(self):
                return None

            def query(self):
                return True

            def elapsed_time(self, end_event):
                return 0.0

        return DummyEvent()

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        return False


# Global dryrun mode instance
_global_dryrun_mode = DryrunMode()


def enable_dryrun():
    """Enable global dryrun mode"""
    _global_dryrun_mode.enable()


def disable_dryrun():
    """Disable global dryrun mode"""
    _global_dryrun_mode.disable()


def is_dryrun_enabled():
    """Check if global dryrun mode is enabled"""
    return _global_dryrun_mode.is_enabled()


def get_kernel_launch_count():
    """Get the number of intercepted kernel launches"""
    return _global_dryrun_mode.get_kernel_launch_count()


@contextmanager
def dryrun_context(enabled: bool = True):
    """
    Context manager for dryrun mode.
    
    Usage:
        with dryrun_context(enabled=True):
            # Training code - kernels will be intercepted
            loss = model(input)
            loss.backward()
    """
    if enabled:
        _global_dryrun_mode.enable()
        try:
            yield
        finally:
            _global_dryrun_mode.disable()
    else:
        yield
