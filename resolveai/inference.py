"""Model backends. Each one exposes generate(messages, temperature) -> str.

Heavy imports (torch, transformers, llama_cpp) happen inside the constructors so the rest of
the project, including the tests, works without a GPU stack installed.
"""
import json
import os

from .actions import parse_action, to_json


class RuleBackend:
    """The hand-written expert from expert.py. Not a language model: used for tests and the GPU-free demo."""

    name = "rules"

    def __init__(self, rng=None):
        self.rng = rng

    def generate(self, messages, temperature=0.0):
        from .expert import next_action

        history = [m for m in messages if m["role"] != "system"]
        action = next_action(history, rng=self.rng)
        return to_json(parse_action(json.dumps(action)))


class ScriptedBackend:
    """Replays canned outputs. Handy for testing how the agent copes with bad model output."""

    name = "scripted"

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def generate(self, messages, temperature=0.0):
        return self.outputs.pop(0)


class RecordingBackend:
    """Wraps another backend and keeps every (prompt, completion) pair. Used to build training data."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "recording")
        self.records = []

    def generate(self, messages, temperature=0.0):
        out = self.inner.generate(messages, temperature=temperature)
        self.records.append({"prompt": [dict(m) for m in messages], "completion": out})
        return out


class TransformersBackend:
    name = "transformers"

    def __init__(self, model_id, adapter_path=None, load_in_4bit=True, max_new_tokens=256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        kwargs = {"device_map": "auto"}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        # Gemma 3 4B has a multimodal config even for text-only usage.
        if model_id == "google/gemma-3-4b-it":
            from transformers import Gemma3ForConditionalGeneration
            self.model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **kwargs)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self._torch = torch

    def generate(self, messages, temperature=0.0):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        gen_kwargs = {"max_new_tokens": self.max_new_tokens, "pad_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with self._torch.no_grad():
            output = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self, gguf_path, n_ctx=4096, n_gpu_layers=0, max_new_tokens=256):
        from llama_cpp import Llama

        self.max_new_tokens = max_new_tokens
        self.llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)

    def generate(self, messages, temperature=0.0):
        out = self.llm.create_chat_completion(
            messages=messages, temperature=temperature, max_tokens=self.max_new_tokens
        )
        return out["choices"][0]["message"]["content"].strip()


def make_backend(kind=None, model_id=None, adapter_path=None, gguf_path=None, load_in_4bit=True):
    """Build a backend from arguments, falling back to environment variables."""
    kind = kind or os.getenv("RESOLVEAI_BACKEND", "rules")
    if kind == "rules":
        return RuleBackend()
    if kind == "transformers":
        model_id = model_id or os.getenv("RESOLVEAI_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
        adapter_path = adapter_path or os.getenv("RESOLVEAI_ADAPTER_PATH") or None
        return TransformersBackend(model_id, adapter_path, load_in_4bit=load_in_4bit)
    if kind == "llamacpp":
        gguf_path = gguf_path or os.getenv("RESOLVEAI_GGUF_PATH")
        if not gguf_path and os.getenv("RESOLVEAI_GGUF_REPO"):
            # Used by the Hugging Face Space: pull the file from the Hub instead of bundling it.
            from huggingface_hub import hf_hub_download
            gguf_path = hf_hub_download(
                os.environ["RESOLVEAI_GGUF_REPO"],
                os.getenv("RESOLVEAI_GGUF_FILE", "resolvelm-q4_k_m.gguf"),
                token=os.getenv("HF_TOKEN"),
            )
        if not gguf_path:
            raise ValueError("Set --gguf, RESOLVEAI_GGUF_PATH or RESOLVEAI_GGUF_REPO for the llamacpp backend")
        return LlamaCppBackend(gguf_path)
    raise ValueError(f"unknown backend: {kind}")
