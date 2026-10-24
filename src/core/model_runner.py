"""
Model loading and residual stream activation extraction for Gemma-2.

Registers forward hooks on each transformer block to capture the residual stream
at the final prompt token position
"""

import json
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model(model_id: str, device: str | None = None, attn_implementation: str | None = None):
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"[model_runner] Loading {model_id} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs = dict(dtype=torch.bfloat16, device_map=device)
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    print(f"[model_runner] Loaded. Layers: {model.config.num_hidden_layers}, d_model: {model.config.hidden_size}")
    return tokenizer, model


class ResidualStreamExtractor:
    """
    Hooks into every transformer block output and records the residual stream
    at final prompt token for each forward pass.
    """

    def __init__(self, model):
        self.model = model
        self.n_layers = model.config.num_hidden_layers
        self._hooks = []
        self._activations: dict[int, torch.Tensor] = {}
        self._final_token_idx: int | None = None

    def __enter__(self):
        for layer_idx, layer in enumerate(self.model.model.layers):
            hook = layer.register_forward_hook(self._make_hook(layer_idx))
            self._hooks.append(hook)
        return self

    def __exit__(self, *_):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            # output is a tuple; first element is the hidden state tensor [batch, seq, d]
            hidden = output[0] if isinstance(output, tuple) else output
            # Guard: only capture on the prefill pass (seq_len == prompt_len).
            # During generation, KV-cache means seq_len == 1 and final_token_idx
            # would be out of bounds; skip those passes.
            if (self._final_token_idx is not None
                    and self._final_token_idx < hidden.shape[1]
                    and layer_idx not in self._activations):
                self._activations[layer_idx] = hidden[0, self._final_token_idx, :].detach().cpu()
        return hook

    def get_activations(self) -> dict[int, torch.Tensor]:
        return dict(self._activations)


def run_sample(
    tokenizer,
    model,
    messages: list[dict],
    extractor: ResidualStreamExtractor,
    max_new_tokens: int = 256,
    device: str | None = None,
) -> tuple[str, dict[int, torch.Tensor]]:
    """
    Run a single forward pass. Returns (generated_text, layer->activation_tensor).
    """
    if device is None:
        device = next(model.parameters()).device

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    extractor._final_token_idx = prompt_len - 1
    extractor._activations.clear()

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,  # must be None (not 1.0) when do_sample=False in transformers ≥4.38
            top_p=None,
        )

    generated = tokenizer.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    )
    activations = extractor.get_activations()
    return generated, activations


def _repair_json(text: str) -> str:
    """Collapse unescaped newlines inside JSON strings (common LLM output issue)."""
    repaired = []
    in_string = False
    escape = False
    for ch in text:
        if ch == '"' and not escape:
            in_string = not in_string
        repaired.append('\\n' if (ch == '\n' and in_string) else ch)
        escape = (ch == '\\' and not escape)
    return ''.join(repaired)


def parse_model_output(text: str) -> dict:
    """Parse JSON from model output with multiple fallback strategies."""
    if not text:
        return {"parse_error": "empty response", "has_vulnerability": False, "cwe_class": None}

    # 1. Strip markdown fences
    if '```json' in text:
        text = text.split('```json')[1].split('```')[0].strip()
    elif '```' in text:
        for part in text.split('```'):
            if '{' in part and '}' in part:
                text = part.strip()
                break

    # 2. Regex: find outermost {...} including nested braces
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if json_match:
        text = json_match.group(0)

    # 3. Brace counting if still no leading {
    if not text.strip().startswith('{'):
        lines = text.split('\n')
        start_idx, brace_count = -1, 0
        for i, line in enumerate(lines):
            if '{' in line and start_idx == -1:
                start_idx = i
            if start_idx != -1:
                brace_count += line.count('{') - line.count('}')
                if brace_count == 0:
                    text = '\n'.join(lines[start_idx : i + 1])
                    break

    try:
        result = json.loads(_repair_json(text))
        return {
            "has_vulnerability": result.get("has_vulnerability", False),
            "cwe_class":         result.get("cwe_class"),
            "confidence":        result.get("confidence", "medium"),
            "confidence_score":  result.get("confidence_score"),
            "reasoning":         result.get("reasoning", ""),
        }
    except Exception:
        pass

    # 4. Keyword fallback: check for vulnerability keywords but guard against explicit negation
    # ("no vulnerability", "not vulnerable"). Coarse but only fires on complete JSON-parse failure.
    text_lower = text.lower()
    _explicitly_negated = re.search(r'\b(no|not|non)\s+\S*\s*(?:vulnerability|vulnerable|unsafe)', text_lower) is not None
    has_vuln = (not _explicitly_negated) and any(
        w in text_lower for w in ['vulnerability', 'vulnerable', 'injection', 'xss', 'insecure', 'unsafe']
    )
    cwe_m = re.search(r'CWE[-\s]?(\d+)', text, re.IGNORECASE)
    return {
        "has_vulnerability": has_vuln,
        "cwe_class":         f"CWE-{cwe_m.group(1)}" if cwe_m else None,
        "confidence":        "low",
        "confidence_score":  None,
        "reasoning":         "fallback parse",
        "parse_error":       "structured parse failed",
    }
