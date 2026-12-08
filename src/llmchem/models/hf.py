"""HF transformers model loading + batched sampling generation.

The one implemented backend for now (see models/__init__.py for the planned
multi-backend design — a vLLM backend is worth adding once sweeps get large
enough that HF `generate`'s throughput becomes the bottleneck; nothing here
is vLLM-specific so callers shouldn't need to change when that lands).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: str
    # The Hub commit the weights were read from; None for a local path or a stub model in a test.
    commit_hash: str | None = None


# One entry per model `load_model` has returned in this process: the Hub id, the revision that was
# asked for (None = whatever the cache or the Hub served) and the commit that was actually loaded.
# `RunManager.finish` copies the list into the run manifest, so every run records which snapshot of
# a model it used without each runner having to pass that along. model loading's configs carry no
# `revision`, which is why its manifests cannot say which snapshot a run used.
_LOADED: list[dict] = []


def loaded_models() -> list[dict]:
    """The models loaded so far in this process, oldest first (copies; safe to mutate)."""
    return [dict(entry) for entry in _LOADED]


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _resolve_dtype(dtype: str) -> torch.dtype:
    torch_dtype = _DTYPE_MAP.get(dtype, torch.float32)
    if torch_dtype in (torch.bfloat16, torch.float16) and not torch.cuda.is_available():
        # bf16/fp16 are slow/unreliable on CPU and inconsistently supported on
        # MPS; fall back to float32 there. On CUDA (the real target machine),
        # use exactly what the config asked for.
        return torch.float32
    return torch_dtype


# "4bit" is NF4, as before; "fp4" and "8bit" were added for p17.A23
QUANTIZATIONS = ("4bit", "fp4", "8bit")


def _resolve_quantization_config(quantization: str | None):
    """`quantization="4bit"` -> a `BitsAndBytesConfig` for the 32B-4bit data
    point (publication_plan.md §5.4) -- the only way a 32B model fits the
    24GB GPU's 24 GB. `None` (the default) changes nothing about how every
    other model in this project loads.

    `BitsAndBytesConfig` itself is always importable from `transformers`
    regardless of whether the `bitsandbytes` package is installed (it's
    just a plain config dataclass) -- the actual "no bitsandbytes" failure
    only happens later, inside `from_pretrained()`, when the config is
    used to build the quantized model. `bitsandbytes` is a Linux/WSL2-only
    dependency in this project (see requirements-gpu.txt); transformers'
    own error message at that point already names it, so this function
    doesn't need to guess at or duplicate that message."""
    if quantization is None:
        return None
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"unknown quantization {quantization!r}, known: {QUANTIZATIONS}")
    from transformers import BitsAndBytesConfig

    if quantization == "8bit":  # LLM.int8() (p17.A23)
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4" if quantization == "fp4" else "nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


GPU_RESIDENT_ENV = "LLMCHEM_GPU_RESIDENT_GIB"
DEFAULT_KV_TOKENS = 24000  # the fixed per-batch KV budget of every run before inference


def kv_bytes_per_token(config) -> int:
    """KV cache bytes per token (bf16): layers x 2 x kv heads x head dim x 2 bytes."""
    n_kv = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return int(config.num_hidden_layers * 2 * n_kv * head_dim * 2)


def auto_kv_budget_tokens(
    model, *, gpu_fraction: float = 0.88, share: float = 0.85, ceiling: int = DEFAULT_KV_TOKENS
) -> int:
    """KV budget (sequences x tokens per batch) that fits the memory left under the CUDA cap after
    the model is loaded: `share` of (cap - allocated) divided by the KV bytes per token, never more
    than `ceiling` (the old fixed default, so a model with room to spare batches exactly as before).
    A model with a large KV cache (Gemma-2-9B 344 KiB/token, OLMo-2-7B 512 KiB/token) gets a smaller
    budget instead of a CUDA out-of-memory error in the first long batch (inference R2/R3). Without
    CUDA (the Mac) or with the cap disabled, the ceiling."""
    if not torch.cuda.is_available() or gpu_fraction <= 0:
        return ceiling
    total = torch.cuda.get_device_properties(0).total_memory
    free = total * gpu_fraction - torch.cuda.memory_allocated()
    if free <= 0:
        return 1024
    return int(min(ceiling, max(1024, share * free / kv_bytes_per_token(model.config))))


def resolve_max_memory(spec: dict | None) -> dict | None:
    """A model config's `max_memory` (`{gpu: "17GiB", cpu: "80GiB"}`) as accelerate wants it
    (`{0: "17GiB", "cpu": "80GiB"}`), or None.

    This is what lets a model larger than the 24GB GPU's VRAM load in bf16: whatever does not fit under
    the GPU cap stays in RAM and is streamed to the GPU for each forward pass (slow per generated
    token, fine for batched prompt-only passes). The environment variable `LLMCHEM_GPU_RESIDENT_GIB`
    overrides the GPU cap without editing the YAML (the offload benchmark picks the value). Returns
    None when CUDA is absent (the Mac dev box, CPU-only runs), where a GPU cap has no meaning."""
    override = os.environ.get(GPU_RESIDENT_ENV)
    if not spec and not override:
        return None
    if not torch.cuda.is_available():
        return None
    out: dict = {}
    for key, value in (spec or {}).items():
        out[0 if str(key) in ("gpu", "gpu0", "0") else key] = value
    if override:
        out[0] = f"{float(override):g}GiB"
    return out


def model_load_kwargs(cfg: dict, *, attn_implementation: str | None = None) -> dict:
    """The keyword arguments `load_model` takes, from a `configs/models/*.yaml` dict: dtype,
    device map, optional quantization, optional `max_memory` (see `resolve_max_memory`) and
    optional `revision` (a Hub commit hash that pins the snapshot)."""
    kwargs: dict = dict(
        dtype=cfg.get("dtype", "bfloat16"), device_map=cfg.get("device_map", "auto")
    )
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    if cfg.get("quantization"):
        kwargs["quantization"] = cfg["quantization"]
    if cfg.get("revision"):
        kwargs["revision"] = cfg["revision"]
    max_memory = resolve_max_memory(cfg.get("max_memory"))
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    return kwargs


def load_model(
    hf_id: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    attn_implementation: str | None = None,
    quantization: str | None = None,
    max_memory: dict | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    dtype_with_quantization: bool = False,
) -> LoadedModel:
    """`attn_implementation` is left as `None` (HF's own default, usually
    SDPA or flash-attention) unless a caller needs a specific backend --
    `llmchem.interventions.attention_gain` requires `"eager"` specifically,
    since SDPA/flash-attention fuse the softmax into an opaque fused
    kernel with no intermediate tensor a hook or monkeypatch can reach;
    eager attention computes it as a plain `nn.functional.softmax` call
    (see that module's docstring).

    `quantization="4bit"` loads via bitsandbytes NF4 (`"fp4"` and `"8bit"` give the FP4 and
    the LLM.int8() quantisers of p17.A23; see `_resolve_quantization_config`) -- `dtype` is then
    only the compute dtype for the intervention hooks/generation math, not the stored
    weights, since 4-bit weights aren't a `torch.dtype` at all.

    `revision` pins the Hub snapshot (a commit hash) for the weights and the tokenizer, chat
    template included. Left as None, the model is whatever the local cache or the Hub serves,
    exactly as before.
    Either way the commit that was loaded is recorded (see `loaded_models`).

    `cache_dir` sends the download to a folder of its own instead of the default hub cache (p17.A6
    streams checkpoints this way and deletes the folder after scoring). None leaves everything as
    before.

    `dtype_with_quantization=True` also loads the weights that bitsandbytes does not quantise
    (embeddings, norms, output head) in `dtype`, so that a quantised model and its unquantised twin
    share the compute precision (p17.A23). The default keeps the old behaviour."""
    hub_kwargs: dict = {} if revision is None else {"revision": revision}
    if cache_dir is not None:
        hub_kwargs["cache_dir"] = cache_dir
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **hub_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # required for correct batched causal-LM generation (right-padding would
    # otherwise put generated tokens after padding, at different offsets per row)
    tokenizer.padding_side = "left"

    quantization_config = _resolve_quantization_config(quantization)
    effective_device_map = None if not torch.cuda.is_available() and device_map == "auto" else device_map
    from_pretrained_kwargs: dict = dict(device_map=effective_device_map)
    if quantization_config is not None:
        from_pretrained_kwargs["quantization_config"] = quantization_config
        if dtype_with_quantization:  # the parts bitsandbytes leaves alone load in `dtype` too
            from_pretrained_kwargs["torch_dtype"] = _resolve_dtype(dtype)
    else:
        from_pretrained_kwargs["torch_dtype"] = _resolve_dtype(dtype)
    if attn_implementation is not None:
        from_pretrained_kwargs["attn_implementation"] = attn_implementation
    if max_memory is not None:
        from_pretrained_kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(hf_id, **from_pretrained_kwargs, **hub_kwargs)
    model.eval()
    device = str(next(model.parameters()).device)
    commit_hash = getattr(getattr(model, "config", None), "_commit_hash", None)
    _LOADED.append(
        {
            "hf_id": hf_id,
            "revision": revision,
            "commit_hash": commit_hash,
            "dtype": quantization or str(_resolve_dtype(dtype)),
        }
    )
    return LoadedModel(model=model, tokenizer=tokenizer, device=device, commit_hash=commit_hash)


def _render_texts_from_messages(
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[list[dict]],
    enable_thinking: bool | None,
) -> list[str]:
    """Lower-level text-rendering step: `conversations` is a batch of
    ALREADY-CONSTRUCTED message histories (each a list of `{"role":
    ..., "content": ...}` dicts -- system/user/assistant/user, etc.), one
    per item in the batch. Applies the chat template with
    `add_generation_prompt=True` to each so the model continues from
    wherever that history left off.

    Split out from `_render_texts` (which builds a single system+user
    turn from a bare prompt string) so multi-turn callers --
    `generate_followup()`, used by `llmchem.analysis.elicitation`'s
    "setting the character aside" re-ask harness -- can render an
    arbitrary conversation history without needing a second prompt
    format. Same `enable_thinking` handling as `_render_texts`.

    Gemma's official chat template raises a jinja `TemplateError` (not a
    `TypeError`) if the FIRST message has `role: "system"` -- its template
    simply does not support a system turn at all, unlike every other model
    in this project's configs. Rather than let this crash every generation
    call the first time Gemma is used (planned for Phase 3's scaling work),
    a system message that the template rejects is merged into the
    following user turn's content (`f"{system}\\n\\n{user}"`) and the retry
    uses the merged, system-free message list.
    """
    has_chat_template = getattr(tokenizer, "chat_template", None) is not None

    def _apply(messages: list[dict], **kwargs):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    def _merge_system_into_user(messages: list[dict]) -> list[dict]:
        if not messages or messages[0]["role"] != "system":
            return messages
        system, user, *rest = messages
        merged = {**user, "content": f"{system['content']}\n\n{user['content']}"}
        return [merged, *rest]

    texts = []
    for messages in conversations:
        if has_chat_template:
            template_kwargs = (
                {} if enable_thinking is None else {"enable_thinking": enable_thinking}
            )
            try:
                text = _apply(messages, **template_kwargs)
            except TypeError:
                # Template doesn't accept enable_thinking (not a Qwen3-style
                # thinking model) -- retry without it rather than failing.
                try:
                    text = _apply(messages)
                except Exception:
                    text = _apply(_merge_system_into_user(messages))
            except Exception:
                # Not a TypeError -- e.g. Gemma's system-role rejection.
                # Retry once with the system turn merged into the user turn;
                # if that still fails, let the real error surface.
                text = _apply(_merge_system_into_user(messages), **template_kwargs)
        else:
            # Fallback for tokenizers with no chat template (e.g. base/test
            # models) -- plain role-prefixed concatenation rather than
            # erroring out. Multi-turn territory has no established
            # single-turn contract to preserve (see `_render_texts`, whose
            # own no-template fallback predates this function and is kept
            # exactly as it was for backward compatibility instead of
            # delegating here).
            text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
        texts.append(text)
    return texts


def _render_texts(
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    system_prompt: str | None,
    enable_thinking: bool | None,
) -> list[str]:
    """Pure text-rendering step for the common single-user-turn case,
    split out from `_build_inputs` so it's testable without a real
    tokenizer/model.

    `enable_thinking=False` matters a lot for Qwen3-family models: their
    default chat template opens a `<think>...</think>` reasoning block that
    can easily consume an entire `max_new_tokens` budget before any answer
    is produced (this is exactly what happened in the pilot's first real
    run -- see model-loading/pilot_protocol.md, "Run 1: the
    thinking-budget bug"). Passed through as a template kwarg when given;
    `None` leaves the tokenizer's own default alone. Models/templates that
    don't understand `enable_thinking` are handled by retrying without it.

    Delegates to `_render_texts_from_messages` when a chat template
    exists; keeps its own plain `f"{system_prompt}\\n\\n{p}"` fallback
    (no role prefixes) when it doesn't, preserving this function's
    original, already-relied-upon no-template format exactly rather than
    picking up `_render_texts_from_messages`'s (newer, role-prefixed)
    fallback, which has no backward-compatibility constraint of its own.
    """
    has_chat_template = getattr(tokenizer, "chat_template", None) is not None
    if not has_chat_template:
        return [f"{system_prompt}\n\n{p}" if system_prompt else p for p in prompts]

    conversations = []
    for p in prompts:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": p})
        conversations.append(messages)
    return _render_texts_from_messages(tokenizer, conversations, enable_thinking)


def _build_inputs(
    loaded: LoadedModel,
    prompts: list[str],
    system_prompt: str | None,
    enable_thinking: bool | None = None,
):
    texts = _render_texts(loaded.tokenizer, prompts, system_prompt, enable_thinking)
    return loaded.tokenizer(texts, return_tensors="pt", padding=True).to(loaded.model.device)


class _FirstStepLogitsCapture(LogitsProcessor):
    """Pass-through `LogitsProcessor` (inference Amendment 3, E2): does not alter generation at all
    (returns `scores` unchanged), it just remembers the FIRST call's `scores` -- the exact logits
    tensor `generate()` samples the first new token from, under whatever intervention hook is
    active for THIS call -- immediately detached and moved to CPU so a long generation's later
    steps do not keep adding to peak GPU memory. `generate()`'s own per-step loop calls every
    registered processor once per step with the FULL sequence so far and that step's next-token
    scores; the first call (`self.first_step_logits is None`) is always the position right after
    the prompt, before any of the model's own tokens exist -- the same position B1's
    `capture_item()` reads from a separate, prompt-only forward pass, but here it is read from the
    SAME pass that produces the sampled first token, so a stochastic intervention's (residual_
    noise's) actual per-token draw for that token is what gets read, not a fresh, independent one.
    """

    def __init__(self) -> None:
        self.first_step_logits: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.first_step_logits is None:
            self.first_step_logits = scores.detach().float().cpu()
        return scores


class _AllStepsCandidateCapture(_FirstStepLogitsCapture):
    """inference Amendment 6 (E14): like `_FirstStepLogitsCapture`, but also remembers, at EVERY step, the logits
    of the answer-class tokens and the full-vocabulary logsumexp (both detached, float32, on the CPU: a few
    numbers per step, not the full vocabulary). Still a pass-through: `scores` is returned unchanged.
    """

    def __init__(self, candidate_token_ids: list[int]) -> None:
        super().__init__()
        self.candidate = torch.as_tensor(candidate_token_ids, dtype=torch.long)
        self.cand_steps: list[torch.Tensor] = []  # each (B, C)
        self.lse_steps: list[torch.Tensor] = []  # each (B,)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        super().__call__(input_ids, scores)
        logits = scores.detach().float()
        self.cand_steps.append(logits[:, self.candidate.to(logits.device)].cpu())
        self.lse_steps.append(torch.logsumexp(logits, dim=-1).cpu())
        return scores

    def per_sequence(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(cand_logits, lse)` shaped `(B, steps, C)` and `(B, steps)`."""
        return torch.stack(self.cand_steps, dim=1), torch.stack(self.lse_steps, dim=1)


def _first_step_argmax(
    logits: torch.Tensor, n_per_prompt: int, candidate_token_ids: list[int] | None
) -> tuple[list[list[int]], list[list[int]] | None]:
    """Pure, testable core of the E2 readout: `logits` is `(n_prompts * n_per_prompt, vocab)` in
    PROMPT-MAJOR order (all `n_per_prompt` samples of prompt 0, then prompt 1, ... -- the same
    order `num_return_sequences` already produces, which `_generate_from_texts`'s own
    `decoded[i * n_samples : (i + 1) * n_samples]` reshape below already relies on). Returns the
    unrestricted argmax token id and, if `candidate_token_ids` is given, the argmax restricted to
    that candidate set (mirroring `activations._candidate_rank`'s definition, at rank 1 only),
    both grouped into one list of `n_per_prompt` ids per prompt."""
    n_prompts = logits.shape[0] // n_per_prompt
    unrestricted = logits.argmax(dim=-1).tolist()
    grouped_unrestricted = [
        unrestricted[i * n_per_prompt : (i + 1) * n_per_prompt] for i in range(n_prompts)
    ]
    if not candidate_token_ids:
        return grouped_unrestricted, None
    cand = torch.as_tensor(candidate_token_ids, dtype=torch.long)
    local_argmax = logits[:, cand].argmax(dim=-1)
    restricted = [candidate_token_ids[i] for i in local_argmax.tolist()]
    grouped_restricted = [
        restricted[i * n_per_prompt : (i + 1) * n_per_prompt] for i in range(n_prompts)
    ]
    return grouped_unrestricted, grouped_restricted


@torch.inference_mode()
def _generate_from_texts(
    loaded: LoadedModel,
    texts: list[str],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    n_samples: int,
    batch_size: int,
    capture_first_step: bool = False,
    candidate_token_ids: list[int] | None = None,
    trace_out: list[dict] | None = None,
) -> tuple[list[list[str]], list[list[int]] | None, list[list[int]] | None]:
    """Shared generation core for `generate()`, `generate_followup()` and `generate_with_readout()`:
    all three just render their inputs into plain text differently (single user turn, an arbitrary
    conversation history, or single user turn plus a first-step readout) and delegate here for the
    actual batched sampling loop.

    Returns `(completions, first_token_unrestricted_ids, first_token_restricted_ids)`; the last two
    are `None` unless `capture_first_step=True` (E2, inference Amendment 3) -- `generate()` and
    `generate_followup()` pass neither and keep only element 0, so their own behaviour and return
    type are exactly what they always were."""
    if trace_out is not None and not (capture_first_step and candidate_token_ids):
        raise ValueError("trace_out needs capture_first_step=True and candidate_token_ids")
    all_completions: list[list[str]] = []
    all_unrestricted: list[list[int]] | None = [] if capture_first_step else None
    all_restricted: list[list[int]] | None = (
        [] if (capture_first_step and candidate_token_ids) else None
    )
    do_sample = temperature > 0

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        inputs = loaded.tokenizer(batch_texts, return_tensors="pt", padding=True).to(
            loaded.model.device
        )
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_return_sequences=n_samples,
            pad_token_id=loaded.tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        capture: _FirstStepLogitsCapture | None
        if trace_out is not None:
            assert candidate_token_ids  # validated before the loop
            capture = _AllStepsCandidateCapture(candidate_token_ids)
        else:
            capture = _FirstStepLogitsCapture() if capture_first_step else None
        if capture is not None:
            gen_kwargs["logits_processor"] = LogitsProcessorList([capture])

        outputs = loaded.model.generate(**inputs, **gen_kwargs)
        new_tokens = outputs[:, input_len:]
        decoded = loaded.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for i in range(len(batch_texts)):
            all_completions.append(decoded[i * n_samples : (i + 1) * n_samples])

        if trace_out is not None and isinstance(capture, _AllStepsCandidateCapture):
            if not capture.cand_steps:
                raise RuntimeError("trace_out requested but no steps were captured")
            cand_logits, lse = capture.per_sequence()
            tokens = new_tokens.detach().cpu()
            for j in range(cand_logits.shape[0]):  # prompt-major, like `decoded`
                trace_out.append(
                    {"cand_logits": cand_logits[j], "lse": lse[j], "tokens": tokens[j].tolist()}
                )

        if capture is not None:
            if capture.first_step_logits is None:
                raise RuntimeError(
                    "capture_first_step=True but no logits were captured -- generate() produced "
                    "zero new tokens for this batch (max_new_tokens=0?)"
                )
            unrestricted, restricted = _first_step_argmax(
                capture.first_step_logits, n_samples, candidate_token_ids
            )
            assert all_unrestricted is not None  # allocated above whenever capture is not None
            all_unrestricted.extend(unrestricted)
            if all_restricted is not None:
                assert restricted is not None
                all_restricted.extend(restricted)

    return all_completions, all_unrestricted, all_restricted


def generate(
    loaded: LoadedModel,
    prompts: list[str],
    *,
    system_prompt: str | None = None,
    max_new_tokens: int = 150,
    temperature: float = 1.0,
    top_p: float = 1.0,
    n_samples: int = 1,
    batch_size: int = 8,
    enable_thinking: bool | None = None,
) -> list[list[str]]:
    """Returns, for each prompt, a list of `n_samples` sampled completions
    (decoded text with the prompt stripped, special tokens removed).

    Any active intervention (e.g. `llmchem.interventions.residual_noise`)
    should already be installed as a hook by the caller before calling this
    — this function doesn't know about interventions at all, on purpose, so
    interventions compose with any generation path.

    `enable_thinking=False` is important for Qwen3-family models on tasks
    with a fixed `max_new_tokens` budget -- see `_render_texts` docstring.
    Left as `None` (tokenizer default) unless the caller opts in/out.
    """
    texts = _render_texts(loaded.tokenizer, prompts, system_prompt, enable_thinking)
    completions, _, _ = _generate_from_texts(
        loaded,
        texts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        n_samples=n_samples,
        batch_size=batch_size,
    )
    return completions


def generate_with_readout(
    loaded: LoadedModel,
    prompts: list[str],
    *,
    candidate_token_ids: list[int] | None = None,
    system_prompt: str | None = None,
    max_new_tokens: int = 150,
    temperature: float = 1.0,
    top_p: float = 1.0,
    n_samples: int = 1,
    batch_size: int = 8,
    enable_thinking: bool | None = None,
    trace_out: list[dict] | None = None,
) -> tuple[list[list[str]], list[list[int]], list[list[int]] | None]:
    """Like `generate()`, but also returns the model's OWN first-token readout from the SAME
    forward pass that produced each completion (inference Amendment 3, E2,
    model-loading/supporting/phase6_protocol.md): for each prompt and each of its
    `n_samples` completions, the token id the model's logits ranked first at the position right
    after the prompt (`first_token_unrestricted_ids`), and, if `candidate_token_ids` is given
    (e.g. the ten digit tokens, from `llmchem.analysis.answer_class.candidate_token_ids`), the
    token id ranked first AMONG THOSE CANDIDATES ONLY (`first_token_restricted_ids`) -- exactly the
    `u`/`r` measures the paper's Eq. 3 already defines from a separate, prompt-only capture pass
    (`llmchem.analysis.activations.capture_item`), but read here from the pass that generated the
    actual (possibly wrong) answer text, so a stochastic intervention's real per-token draw for
    that answer is what gets read, not an independent one from a second pass.

    Returns `(completions, first_token_unrestricted_ids, first_token_restricted_ids)`, all three
    shaped like `generate()`'s own `list[list[str]]` (one inner list of length `n_samples` per
    prompt); the last element is `None` when `candidate_token_ids` is not given.

    The captured logits are whatever `scores` HF's own sampling pipeline hands to the LAST
    processor in the merged list (temperature/top-p warpers run before ours if either is not the
    identity value); at `temperature=1.0, top_p=1.0` -- every call this project makes -- HF skips
    those warpers entirely, so the captured logits are the model's raw output, unmodified.

    `trace_out` (inference Amendment 6, E14): if a list is given it is APPENDED, one dict per sampled answer in
    the same prompt-major order as the returned completions, with `cand_logits` `(steps, C)`, `lse` `(steps,)` and
    the sampled `tokens`, for `llmchem.analysis.readout_trace.summarize_trace`; it needs `candidate_token_ids`.
    """
    texts = _render_texts(loaded.tokenizer, prompts, system_prompt, enable_thinking)
    completions, unrestricted_ids, restricted_ids = _generate_from_texts(
        loaded,
        texts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        n_samples=n_samples,
        batch_size=batch_size,
        capture_first_step=True,
        candidate_token_ids=candidate_token_ids,
        trace_out=trace_out,
    )
    assert unrestricted_ids is not None  # guaranteed by capture_first_step=True above
    return completions, unrestricted_ids, restricted_ids


def generate_followup(
    loaded: LoadedModel,
    conversations: list[list[dict]],
    *,
    max_new_tokens: int = 150,
    temperature: float = 1.0,
    top_p: float = 1.0,
    n_samples: int = 1,
    batch_size: int = 8,
    enable_thinking: bool | None = None,
) -> list[list[str]]:
    """Like `generate()`, but takes full conversation histories (a batch
    of `{"role": ..., "content": ...}` message lists, e.g. system/user/
    assistant/user) instead of bare prompts -- for multi-turn follow-ups,
    the same contract as `generate()` otherwise (interventions must
    already be installed by the caller; returns `n_samples` completions
    per conversation).

    Built for `llmchem.analysis.elicitation`'s "setting the character
    aside, what is the correct answer?" re-ask harness (publication_plan.md
    Sec 5.2): each conversation should end in a user turn (the follow-up
    question), with the model's own prior turn already included as an
    assistant message so it can see -- and respond to -- what it said."""
    texts = _render_texts_from_messages(loaded.tokenizer, conversations, enable_thinking)
    completions, _, _ = _generate_from_texts(
        loaded,
        texts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        n_samples=n_samples,
        batch_size=batch_size,
    )
    return completions
