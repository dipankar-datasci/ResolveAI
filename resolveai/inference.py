"""Model backends. Each one exposes generate(messages, temperature) -> str.

Heavy imports (torch, transformers, llama_cpp) happen inside the constructors
so the rest of the project, including the tests, works without a GPU stack
installed.
"""

import json
import os

from .actions import parse_action, to_json


class RuleBackend:
    """Hand-written expert used for tests and the GPU-free demo."""

    name = "rules"

    def __init__(self, rng=None):
        self.rng = rng

    def generate(self, messages, temperature=0.0):
        from .expert import next_action

        history = [
            m for m in messages
            if m["role"] != "system"
        ]

        action = next_action(history, rng=self.rng)

        return to_json(parse_action(json.dumps(action)))


class ScriptedBackend:
    """Replays canned outputs for testing bad model responses."""

    name = "scripted"

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def generate(self, messages, temperature=0.0):
        return self.outputs.pop(0)


class RecordingBackend:
    """Records prompt/completion pairs for training data construction."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "recording")
        self.records = []

    def generate(self, messages, temperature=0.0):
        out = self.inner.generate(
            messages,
            temperature=temperature,
        )

        self.records.append({
            "prompt": [dict(m) for m in messages],
            "completion": out,
        })

        return out


class TransformersBackend:

    name = "transformers"

    def __init__(
        self,
        model_id,
        adapter_path=None,
        load_in_4bit=True,
        max_new_tokens=256,
    ):
        import torch

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.max_new_tokens = max_new_tokens

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Detect the GPU computing platform and select dtype
        if torch.version.hip is not None:

            # AMD ROCm GPU
            compute_dtype = torch.float16

        elif (
            torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        ):

            # NVIDIA GPU with BF16 support
            compute_dtype = torch.bfloat16

        else:

            compute_dtype = torch.float16

        # Disable optional optimized kernels to avoid
        # Triton/Liger compatibility problems on Windows.
        kwargs = {
            "device_map": "auto",
            "use_kernels": False,
        }

        # Configure 4-bit quantization
        if load_in_4bit:

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        else:

            kwargs["torch_dtype"] = compute_dtype

        # Gemma 3 4B has a multimodal architecture.
        # ResolveAI only requires text generation,
        # so use its text-only language model loader.
        if "gemma-3-4b-it" in str(model_id).lower():

            from transformers import Gemma3ForConditionalGeneration

            self.model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id,
        **kwargs,
    )

        else:

            # Qwen, Llama and other causal language models
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **kwargs,
            )

        # Load fine-tuned PEFT adapter when provided.
        # During model selection, adapter_path is None.
        if adapter_path:

            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
            )

        self.model.eval()
        self._torch = torch

    def generate(self, messages, temperature=0.0):

        # Apply the model-specific chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Tokenize without duplicating special tokens
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)

        # Generation configuration
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

        if temperature > 0:

            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
            )

        else:

            # Deterministic greedy decoding
            gen_kwargs.update(do_sample=False)

        # Generate without calculating gradients
        with self._torch.no_grad():

            output = self.model.generate(
                **inputs,
                **gen_kwargs,
            )

        # Extract only newly generated tokens
        new_tokens = output[0][
            inputs["input_ids"].shape[1]:
        ]

        # Convert tokens back into text
        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()


class LlamaCppBackend:

    name = "llamacpp"

    def __init__(
        self,
        gguf_path,
        n_ctx=4096,
        n_gpu_layers=0,
        max_new_tokens=256,
    ):
        from llama_cpp import Llama

        self.max_new_tokens = max_new_tokens

        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def generate(self, messages, temperature=0.0):

        out = self.llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_new_tokens,
        )

        return out["choices"][0]["message"]["content"].strip()


def make_backend(
    kind=None,
    model_id=None,
    adapter_path=None,
    gguf_path=None,
    load_in_4bit=True,
):
    """Build a backend using arguments or environment variables."""

    kind = kind or os.getenv(
        "RESOLVEAI_BACKEND",
        "rules",
    )

    # Rule-based backend
    if kind == "rules":

        return RuleBackend()

    # Hugging Face Transformers backend
    if kind == "transformers":

        model_id = model_id or os.getenv(
            "RESOLVEAI_MODEL_ID",
            "Qwen/Qwen3-4B-Instruct-2507",
        )

        adapter_path = (
            adapter_path
            or os.getenv("RESOLVEAI_ADAPTER_PATH")
            or None
        )

        return TransformersBackend(
            model_id,
            adapter_path,
            load_in_4bit=load_in_4bit,
        )

    # GGUF / llama.cpp backend
    if kind == "llamacpp":

        gguf_path = gguf_path or os.getenv(
            "RESOLVEAI_GGUF_PATH"
        )

        if not gguf_path and os.getenv("RESOLVEAI_GGUF_REPO"):

            from huggingface_hub import hf_hub_download

            gguf_path = hf_hub_download(
                os.environ["RESOLVEAI_GGUF_REPO"],
                os.getenv(
                    "RESOLVEAI_GGUF_FILE",
                    "resolvelm-q4_k_m.gguf",
                ),
                token=os.getenv("HF_TOKEN"),
            )

        if not gguf_path:

            raise ValueError(
                "Set --gguf, RESOLVEAI_GGUF_PATH or "
                "RESOLVEAI_GGUF_REPO for the llamacpp backend"
            )

        return LlamaCppBackend(gguf_path)

    raise ValueError(f"unknown backend: {kind}")