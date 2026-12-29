"""Runtime acceleration helpers for Kandinsky ImageSR inference."""

from __future__ import annotations

import torch


def enable_cudnn_attention(transformer, device: torch.device) -> bool:
    """Route Kandinsky self-attention through Diffusers' native cuDNN SDPA backend.

    Diffusers' default ``native`` attention backend calls PyTorch SDPA with
    non-contiguous [B, S, H, D] views; on Blackwell that falls back to the
    efficient kernel (~2.4x slower than cuDNN). The built-in ``_native_cudnn``
    backend makes the views contiguous and pins the cuDNN kernel explicitly.
    The switch is skipped silently when cuDNN SDPA is unavailable or unsupported
    on the active GPU / PyTorch build, so callers can keep using the default.

    Returns:
        True if all Kandinsky attention processors were switched, else False.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        from diffusers.models.transformers.transformer_kandinsky import Kandinsky5Attention

        probe = torch.randn(1, 20, 4096, 128, device=device, dtype=torch.bfloat16)
        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(probe, probe, probe, dropout_p=0.0, is_causal=False)
        del probe
    except Exception:
        return False

    processors = []
    for module in transformer.modules():
        if isinstance(module, Kandinsky5Attention):
            processor = getattr(module, "processor", None)
            if processor is None or not hasattr(processor, "_attention_backend"):
                return False
            processors.append(processor)
    if not processors:
        return False
    for processor in processors:
        processor._attention_backend = "_native_cudnn"
    return True