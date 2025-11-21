# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Dryrun Accelerator Wrapper

This module provides a wrapper around accelerators that intercepts kernel launches
while still allowing memory allocation for validation purposes.
"""

import torch
import functools
from contextlib import contextmanager
from typing import Optional

from .abstract_accelerator import DeepSpeedAccelerator


class DryrunAcceleratorWrapper(DeepSpeedAccelerator):
    """
    Wrapper around an accelerator that intercepts CUDA operations in dryrun mode.
    
    In dryrun mode:
    - Memory allocation still occurs (for validation)
    - Kernel launches are intercepted and skipped
    - Synchronization operations are no-ops
    - Stream operations are no-ops
    """

    def __init__(self, base_accelerator: DeepSpeedAccelerator):
        self._base = base_accelerator
        self._dryrun_enabled = False
        self._kernel_launch_count = 0

    def enable_dryrun(self):
        """Enable dryrun mode"""
        self._dryrun_enabled = True
        self._kernel_launch_count = 0

    def disable_dryrun(self):
        """Disable dryrun mode"""
        self._dryrun_enabled = False

    def is_dryrun_enabled(self):
        """Check if dryrun mode is enabled"""
        return self._dryrun_enabled

    def get_kernel_launch_count(self):
        """Get the number of intercepted kernel launches"""
        return self._kernel_launch_count

    def _intercept_kernel_launch(self, func, *args, **kwargs):
        """Intercept a kernel launch operation"""
        if self._dryrun_enabled:
            self._kernel_launch_count += 1
            # Return a dummy result if needed
            return None
        else:
            return func(*args, **kwargs)

    # Delegate all abstract methods to base accelerator, intercepting where needed

    def is_synchronized_device(self):
        return self._base.is_synchronized_device()

    def use_host_timers(self):
        return self._base.use_host_timers()

    def resolves_data_dependency(self):
        return self._base.resolves_data_dependency()

    def handles_memory_backpressure(self):
        return self._base.handles_memory_backpressure()

    # Device APIs - delegate to base
    def device_name(self, device_index):
        return self._base.device_name(device_index)

    def device(self, device_index=None):
        return self._base.device(device_index)

    def set_device(self, device_index):
        return self._base.set_device(device_index)

    def current_device(self):
        return self._base.current_device()

    def current_device_name(self):
        return self._base.current_device_name()

    def device_count(self):
        return self._base.device_count()

    def synchronize(self, device_index=None):
        """In dryrun mode, synchronization is a no-op"""
        if self._dryrun_enabled:
            return None
        return self._base.synchronize(device_index)

    # RNG APIs - delegate to base
    def random(self):
        return self._base.random()

    def set_rng_state(self, new_state, device_index=None):
        if self._dryrun_enabled:
            return None
        return self._base.set_rng_state(new_state, device_index)

    def get_rng_state(self, device_index=None):
        return self._base.get_rng_state(device_index)

    def manual_seed(self, seed):
        if self._dryrun_enabled:
            return None
        return self._base.manual_seed(seed)

    def manual_seed_all(self, seed):
        if self._dryrun_enabled:
            return None
        return self._base.manual_seed_all(seed)

    def initial_seed(self):
        return self._base.initial_seed()

    def default_generator(self, device_index):
        return self._base.default_generator(device_index)

    # Streams/Events - intercept in dryrun mode
    @property
    def Stream(self):
        return self._base.Stream

    def stream(self, stream):
        """In dryrun mode, stream operations are no-ops"""
        if self._dryrun_enabled:
            return None
        return self._base.stream(stream)

    def current_stream(self, device_index=None):
        return self._base.current_stream(device_index)

    def default_stream(self, device_index=None):
        return self._base.default_stream(device_index)

    @property
    def Event(self):
        return self._base.Event

    # Memory management - delegate to base (memory allocation should still work)
    def empty_cache(self):
        if self._dryrun_enabled:
            return None
        return self._base.empty_cache()

    def memory_allocated(self, device_index=None):
        return self._base.memory_allocated(device_index)

    def max_memory_allocated(self, device_index=None):
        return self._base.max_memory_allocated(device_index)

    def reset_max_memory_allocated(self, device_index=None):
        return self._base.reset_max_memory_allocated(device_index)

    def memory_cached(self, device_index=None):
        return self._base.memory_cached(device_index)

    def max_memory_cached(self, device_index=None):
        return self._base.max_memory_cached(device_index)

    def reset_max_memory_cached(self, device_index=None):
        return self._base.reset_max_memory_cached(device_index)

    def memory_stats(self, device_index=None):
        return self._base.memory_stats(device_index)

    def reset_peak_memory_stats(self, device_index=None):
        return self._base.reset_peak_memory_stats(device_index)

    def memory_reserved(self, device_index=None):
        return self._base.memory_reserved(device_index)

    def max_memory_reserved(self, device_index=None):
        return self._base.max_memory_reserved(device_index)

    def total_memory(self, device_index=None):
        return self._base.total_memory(device_index)

    def available_memory(self, device_index=None):
        return self._base.available_memory(device_index)

    # Data types - delegate to base
    def is_bf16_supported(self):
        return self._base.is_bf16_supported()

    def is_fp16_supported(self):
        return self._base.is_fp16_supported()

    def supported_dtypes(self):
        return self._base.supported_dtypes()

    # Misc - delegate to base
    def amp(self):
        return self._base.amp()

    def is_available(self):
        return self._base.is_available()

    def range_push(self, msg):
        if self._dryrun_enabled:
            return None
        return self._base.range_push(msg)

    def range_pop(self):
        if self._dryrun_enabled:
            return None
        return self._base.range_pop()

    def lazy_call(self, callback):
        """In dryrun mode, lazy calls are executed immediately but kernels are skipped"""
        if self._dryrun_enabled:
            # Still call the callback but it won't launch kernels
            try:
                callback()
            except Exception:
                pass  # Ignore errors in dryrun mode
            return None
        return self._base.lazy_call(callback)

    def communication_backend_name(self):
        return self._base.communication_backend_name()

    def is_triton_supported(self):
        return self._base.is_triton_supported()

    # Graph operations - intercept in dryrun mode
    def create_graph(self):
        if self._dryrun_enabled:
            # Return a dummy graph object
            class DummyGraph:
                def replay(self):
                    pass
            return DummyGraph()
        return self._base.create_graph()

    def capture_to_graph(self, graph, pool=None, stream=None):
        """In dryrun mode, graph capture is a no-op"""
        if self._dryrun_enabled:
            return None
        return self._base.capture_to_graph(graph, pool, stream)

    def replay_graph(self, graph):
        """In dryrun mode, graph replay is a no-op"""
        if self._dryrun_enabled:
            return None
        return self._base.replay_graph(graph)

    # Tensor operations - delegate to base (memory allocation should work)
    @property
    def BFloat16Tensor(self):
        return self._base.BFloat16Tensor

    @property
    def ByteTensor(self):
        return self._base.ByteTensor

    @property
    def DoubleTensor(self):
        return self._base.DoubleTensor

    @property
    def FloatTensor(self):
        return self._base.FloatTensor

    @property
    def HalfTensor(self):
        return self._base.HalfTensor

    @property
    def IntTensor(self):
        return self._base.IntTensor

    @property
    def LongTensor(self):
        return self._base.LongTensor

    def pin_memory(self, tensor, align_bytes=1):
        return self._base.pin_memory(tensor, align_bytes)

    def is_pinned(self, tensor):
        return self._base.is_pinned(tensor)

    def on_accelerator(self, tensor):
        return self._base.on_accelerator(tensor)

    def op_builder_dir(self):
        return self._base.op_builder_dir()

    def create_op_builder(self, class_name):
        return self._base.create_op_builder(class_name)

    def get_op_builder(self, class_name):
        return self._base.get_op_builder(class_name)

    def build_extension(self):
        return self._base.build_extension()

    def export_envs(self):
        return self._base.export_envs()

    def visible_devices_envs(self):
        return self._base.visible_devices_envs()

    def set_visible_devices_envs(self, current_env, local_accelerator_ids):
        return self._base.set_visible_devices_envs(current_env, local_accelerator_ids)

    def get_compile_backend(self):
        return self._base.get_compile_backend()

    def set_compile_backend(self, backend):
        return self._base.set_compile_backend(backend)


# Context manager for dryrun mode
@contextmanager
def dryrun_context(accelerator: DeepSpeedAccelerator, enabled: bool = True):
    """
    Context manager to enable/disable dryrun mode on an accelerator.
    
    Usage:
        with dryrun_context(get_accelerator(), enabled=True):
            # Training code here - kernels will be intercepted
            ...
    """
    if isinstance(accelerator, DryrunAcceleratorWrapper):
        old_state = accelerator.is_dryrun_enabled()
        accelerator.enable_dryrun() if enabled else accelerator.disable_dryrun()
        try:
            yield accelerator
        finally:
            accelerator.enable_dryrun() if old_state else accelerator.disable_dryrun()
    else:
        # If accelerator is not wrapped, wrap it temporarily
        wrapper = DryrunAcceleratorWrapper(accelerator)
        wrapper.enable_dryrun() if enabled else wrapper.disable_dryrun()
        try:
            yield wrapper
        finally:
            pass
