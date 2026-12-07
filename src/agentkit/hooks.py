"""Forward-hook utilities for residual-stream capture and steering.

Works for Qwen2 / Qwen3 / Llama / Mistral decoder stacks, which all expose
their transformer blocks at ``model.model.layers[i]``. Each block's forward
returns a tuple whose first element is the residual-stream hidden state of
shape ``[batch, seq, d_model]`` -- that is what we read (capture) and write
(steer).
"""
from __future__ import annotations

import contextlib
from typing import Dict, List, Sequence, Union

import numpy as np
import torch


def _get_layers(model) -> torch.nn.ModuleList:
    """Return the decoder block list, handling the common nesting layouts."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        "Could not locate decoder layers on this model "
        "(expected model.model.layers)."
    )


def get_num_layers(model) -> int:
    """Number of decoder blocks."""
    return len(_get_layers(model))


def get_hidden_size(model) -> int:
    """Residual-stream width (d_model)."""
    cfg = model.config
    return int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0)))


def _block_output_hidden(output):
    """Extract the hidden-state tensor from a block's forward output.

    Decoder blocks return either a bare tensor or a tuple ``(hidden, ...)``.
    """
    if isinstance(output, tuple):
        return output[0]
    return output


@torch.no_grad()
def capture_residual(
    model,
    tok,
    prompts: List[str],
    layer_indices: Sequence[int],
    token_pos: Union[str, int] = "last",
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Capture residual-stream hidden states at chosen layers/positions.

    Parameters
    ----------
    prompts:
        Already chat-formatted prompt strings (see ``models.chat_format``).
    layer_indices:
        Decoder block indices whose *output* hidden state is captured.
    token_pos:
        ``'last'`` (default) -> last non-pad token of each sequence;
        ``'mean'`` -> mean over non-pad tokens; an ``int`` -> that absolute
        position index into the (left-padded) sequence.

    Returns
    -------
    dict mapping ``layer_index -> np.ndarray`` of shape ``[N, d_model]`` where
    ``N == len(prompts)``, ordered the same as ``prompts``.
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    layer_indices = list(layer_indices)

    collected: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(
            chunk,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        attn = enc["attention_mask"]  # [B, T]; left-padded -> 0s on the left.

        captured: Dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(li: int):
            def hook(_module, _inp, output):
                captured[li] = _block_output_hidden(output).detach()

            return hook

        try:
            for li in layer_indices:
                handles.append(layers[li].register_forward_hook(make_hook(li)))
            model(**enc)
        finally:
            for h in handles:
                h.remove()

        for li in layer_indices:
            hs = captured[li].float()  # [B, T, d]
            if token_pos == "last":
                # Last non-pad index per row.
                last_idx = attn.sum(dim=1).long() - 1
                # With left padding the last real token is the final column,
                # but compute robustly regardless of padding side.
                seq_len = attn.shape[1]
                # index of last position where attention_mask == 1
                rev = torch.flip(attn, dims=[1])
                first_real_from_right = rev.float().argmax(dim=1)
                pos = (seq_len - 1) - first_real_from_right
                vec = hs[torch.arange(hs.shape[0]), pos]  # [B, d]
            elif token_pos == "mean":
                mask = attn.unsqueeze(-1).float()
                vec = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            elif isinstance(token_pos, int):
                vec = hs[:, token_pos]
            else:
                raise ValueError(f"Unsupported token_pos: {token_pos!r}")
            collected[li].append(vec.cpu().numpy())

    return {li: np.concatenate(collected[li], axis=0) for li in layer_indices}


class SteeringHook:
    """Adds ``alpha * vector`` to a layer's residual-stream output.

    The same forward hook used for capture is reused for writing: we add the
    steering vector to the block output's hidden state. By default it is added
    to *every* position of the sequence (documented limitation: we do not try
    to restrict to post-prompt positions, which is awkward during incremental
    decoding because cached steps only see one new token at a time -- adding to
    all positions is the standard, simplest behaviour).
    """

    def __init__(self, vector: np.ndarray, alpha: float = 1.0):
        self.alpha = float(alpha)
        self._vec_np = np.asarray(vector, dtype=np.float32).reshape(-1)
        self._vec: torch.Tensor | None = None  # lazily moved to device/dtype

    def __call__(self, _module, _inp, output):
        hidden = _block_output_hidden(output)
        if self._vec is None or self._vec.device != hidden.device:
            self._vec = torch.tensor(
                self._vec_np, device=hidden.device, dtype=hidden.dtype
            )
        add = self.alpha * self._vec
        hidden = hidden + add  # broadcasts over [B, T, d]
        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden


@contextlib.contextmanager
def add_steering(model, layer_to_vec: Dict[int, np.ndarray], alpha: float = 1.0):
    """Context manager that registers steering hooks on the given layers.

    Parameters
    ----------
    layer_to_vec:
        Mapping ``layer_index -> direction vector`` (shape ``[d_model]``).
    alpha:
        Global scaling applied to every vector.

    On exit all hooks are removed, restoring the model.
    """
    layers = _get_layers(model)
    handles = []
    try:
        for li, vec in layer_to_vec.items():
            hook = SteeringHook(vec, alpha=alpha)
            handles.append(layers[li].register_forward_hook(hook))
        yield model
    finally:
        for h in handles:
            h.remove()
