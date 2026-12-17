"""Llama-3 + PEFT/LoRA: clinical text encoder and report generator.

Heavy imports (transformers/peft/bitsandbytes) happen lazily inside functions so
the rest of the project works without them.
"""
from __future__ import annotations

from pathlib import Path

from pneumoniadx.common import config as C

PROMPT_TEMPLATE = (
    "You are a radiology assistant drafting a chest X-ray report for physician review.\n"
    "Clinical history: {history}\n"
    "AI evidence: pneumonia probability {prob:.2f}; strongest visual evidence in the {region}.\n"
    "Write FINDINGS and IMPRESSION using only this information. Do not describe "
    "findings that are not supported by it.\n"
    "### Report:\n"
)


def build_prompt(history: str, prob: float, region: str | None) -> str:
    """Single prompt format shared by LoRA training and inference."""
    return PROMPT_TEMPLATE.format(
        history=(history or "No clinical history provided.").strip(),
        prob=prob, region=region or "no clear region")


def load_llm(base: str = C.LLM_BASE_MODEL, adapter: str | Path | None = None,
             four_bit: bool | str = "auto", trainable: bool = False):
    """Load Llama-3 (optionally 4-bit) and optionally a LoRA adapter.

    Returns (model, tokenizer). On CPU or without bitsandbytes the model loads in
    full precision (slow, but works for tiny models / tests).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    if four_bit == "auto":
        try:
            import bitsandbytes  # noqa: F401
            four_bit = cuda
        except ImportError:
            four_bit = False

    kwargs = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float16 if cuda else torch.float32
        if cuda:
            kwargs["device_map"] = "auto"

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)

    if adapter is not None and Path(adapter).exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model, tok


def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Wrap a (possibly 4-bit) base model with a trainable LoRA adapter."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


class ClinicalTextEncoder:
    """Frozen (LoRA-adapted) Llama-3 used as the clinical-text encoder.

    ``encode`` returns last-layer hidden states (B,T,H) float32 + attention mask,
    which the cross-attention fusion consumes.
    """

    def __init__(self, model, tokenizer, max_len: int = 48):
        self.model, self.tok, self.max_len = model, tokenizer, max_len
        self.hidden_size = model.config.hidden_size
        self.device = next(model.parameters()).device

    def encode(self, texts: list[str]):
        import torch
        self.tok.padding_side = "right"
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_len).to(self.device)
        self.model.eval()
        with torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
        return out.hidden_states[-1].float(), enc["attention_mask"]


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 220,
                  temperature: float = 0.0) -> str:
    import torch
    tokenizer.padding_side = "left"
    dev = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(dev)
    model.eval()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens,
                             do_sample=temperature > 0, temperature=temperature or None,
                             pad_token_id=tokenizer.pad_token_id,
                             repetition_penalty=1.05)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
