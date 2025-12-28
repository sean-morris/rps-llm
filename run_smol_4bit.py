import argparse
import os
import sys
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
DEFAULT_PROMPT = "Explain what a foundation model is in two sentences."


def resolve_device_map(force_mps: bool, force_cpu: bool) -> str | dict:
    """Choose device map: CPU override, otherwise auto or MPS."""
    if force_cpu:
        return {"": "cpu"}
    if force_mps and torch.backends.mps.is_available():
        return {"": "mps"}
    return "auto"


def load_model(device_map: str | dict, force_cpu: bool) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load tokenizer and 4-bit quantized model."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    use_cuda = torch.cuda.is_available()
    use_4bit = use_cuda and not force_cpu

    quant_cfg = BitsAndBytesConfig(load_in_4bit=True) if use_4bit else None
    dtype = torch.float32 if force_cpu else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map=device_map,
        dtype=dtype,
        quantization_config=quant_cfg,
    )
    return tokenizer, model


def generate(prompt: str, max_new_tokens: int, temperature: float, force_mps: bool, force_cpu: bool) -> str:
    device_map = resolve_device_map(force_mps, force_cpu)
    tokenizer, model = load_model(device_map, force_cpu)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0], skip_special_tokens=True)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SmolLM2-1.7B in 4-bit on macOS.")
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT, help="Prompt text")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument(
        "--force-mps",
        action="store_true",
        help="Force MPS (Apple GPU) if available; otherwise uses auto placement.",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Force CPU placement (disables MPS); safer if GPU is unavailable.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    try:
        text = generate(
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            force_mps=args.force_mps,
            force_cpu=args.force_cpu,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"Error during generation: {exc}\n")
        return 1

    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
