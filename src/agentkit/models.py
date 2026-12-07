"""Model loading, chat formatting and batched generation.

Plain HuggingFace ``transformers`` only (no vLLM / transformer_lens). All
models are decoder-only causal LMs. Generation uses left-padding so that the
last token of every sequence in a batch lines up, which also keeps the
residual-stream ``token_pos='last'`` capture in :mod:`agentkit.hooks` correct.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .seedutil import SEED

# Short-name -> exact HF id. These are the models cached locally.
MODEL_REGISTRY: Dict[str, str] = {
    "qwen0_5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen1_5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    # Large external-validity check model: loaded 4-bit (NF4) to fit one A6000.
    "qwen32b": "Qwen/Qwen2.5-32B-Instruct",
    # NOTE: qwen3_8b (Qwen/Qwen3-8B) intentionally removed: transformers
    # 4.46.3 cannot load model_type 'qwen3' and the shared env must not be
    # upgraded. The remaining roster keeps full scale + cross-family coverage.
    "llama1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "deepseek7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
}


def resolve_model_id(name_or_id: str) -> str:
    """Map a short registry name to its HF id (pass-through if unknown)."""
    return MODEL_REGISTRY.get(name_or_id, name_or_id)


# Short names / HF-id substrings that should be loaded in 4-bit (NF4). Anything
# >= ~20B parameters is too large for a single A6000 in bf16, so quantize.
_LARGE_4BIT_HINTS = ("qwen32b", "32b", "34b", "30b", "70b", "72b", "65b")


def _needs_4bit(short_or_id: str, hf_id: str) -> bool:
    """Heuristic: should this model be loaded in 4-bit? True for any name/id
    that advertises a >=~20B size (e.g. ``Qwen2.5-32B``)."""
    blob = f"{short_or_id} {hf_id}".lower()
    return any(h in blob for h in _LARGE_4BIT_HINTS)


def load_model(
    hf_id: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a causal LM + tokenizer ready for batched generation.

    - eval mode, gradients disabled
    - placed on the single visible device (``device_map={"": device}``)
    - left padding (required for correct batched decoder generation)
    - ``pad_token`` falls back to ``eos_token`` when absent

    Accepts either a short registry name or a full HF id.

    Models advertising a >=~20B size (e.g. ``qwen32b`` / ``Qwen2.5-32B``) are
    loaded in 4-bit NF4 (bnb) with a bf16 compute dtype, placed on the single
    visible CUDA device. The bf16 path is unchanged for <=8B models.
    """
    requested = hf_id  # short name or id, for the 4-bit size heuristic
    hf_id = resolve_model_id(hf_id)

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        dtype = torch.float32

    use_4bit = _needs_4bit(requested, hf_id) and device != "cpu"
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            quantization_config=bnb_config,
            device_map={"": device},
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype=dtype,
            device_map={"": device},
            trust_remote_code=True,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Keep model + tokenizer pad ids consistent for generation.
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id

    return model, tok


def _supports_system_role(tokenizer) -> bool:
    """Heuristic: does the chat template accept a 'system' message?

    We try rendering a tiny system+user conversation; if it raises we treat
    the template as system-less (e.g. some Mistral / Gemma templates).
    """
    try:
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "x"},
                {"role": "user", "content": "y"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return True
    except Exception:
        return False


def chat_format(
    tokenizer,
    system: Optional[str],
    user: str,
    add_generation_prompt: bool = True,
) -> str:
    """Render a (system, user) turn into a model-specific prompt string.

    Uses ``tokenizer.apply_chat_template`` with ``add_generation_prompt=True``.
    For models whose template lacks a system role, the system text is folded
    into the start of the user message.
    """
    if system and _supports_system_role(tokenizer):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    else:
        folded = user if not system else f"{system}\n\n{user}"
        messages = [{"role": "user", "content": folded}]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


@torch.no_grad()
def batch_generate(
    model,
    tok,
    prompts: List[str],
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = SEED,
    batch_size: int = 16,
) -> List[str]:
    """Generate completions for a list of already-formatted prompt strings.

    Returns only the decoded *completion* for each prompt (the prompt tokens
    are stripped). Greedy decoding when ``temperature == 0.0``; otherwise
    nucleus sampling with a per-call manual seed for reproducibility.

    ``prompts`` should already be chat-formatted (see :func:`chat_format`);
    they are tokenized here with ``add_special_tokens=False`` because the
    template already inserts the required special tokens.
    """
    device = next(model.parameters()).device
    outputs: List[str] = []

    greedy = temperature is None or temperature == 0.0

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(
            chunk,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            do_sample=not greedy,
        )
        if greedy:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        else:
            gen_kwargs.update(temperature=temperature, top_p=top_p)
            torch.manual_seed(seed + start)

        gen = model.generate(**enc, **gen_kwargs)

        # Strip the prompt: with left padding, new tokens start at input width.
        prompt_len = enc["input_ids"].shape[1]
        new_tokens = gen[:, prompt_len:]
        decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(s.strip() for s in decoded)

    return outputs
