"""Local language model for Part D (triage, grounded answers, judge), with a deterministic stub fallback.

Free path: Qwen2.5-0.5B-Instruct through Hugging Face transformers on CPU (downloaded once, then offline).
Set the environment variable ZOMATO_LLM=stub to force the stub, or ZOMATO_LLM=local to require the model.
With no setting, the model is used if it can be loaded and the stub otherwise; `backend()` says which ran.
"""
import os

MODEL_NAME = os.environ.get("ZOMATO_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
_STATE = {"tried": False, "model": None, "tokenizer": None, "error": None}


def _load():
    if _STATE["tried"]:
        return _STATE["model"] is not None
    _STATE["tried"] = True
    if os.environ.get("ZOMATO_LLM", "").lower() == "stub":
        _STATE["error"] = "stub forced by ZOMATO_LLM=stub"
        return False
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        _STATE["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_NAME)
        _STATE["model"] = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        _STATE["model"].eval()
        return True
    except Exception as exc:                       # no internet, not enough memory, missing package ...
        if os.environ.get("ZOMATO_LLM", "").lower() == "local":
            raise
        _STATE["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return False


def backend():
    """'local:<model name>' if the language model is loaded, else 'stub (<reason>)'."""
    return f"local:{MODEL_NAME}" if _load() else f"stub ({_STATE['error']})"


def is_local():
    return _load()


def generate(prompt, max_new_tokens=64, system=None):
    """Greedy (deterministic) generation for one user prompt. Requires the local model."""
    if not _load():
        raise RuntimeError("local model not available; callers must use their stub")
    import torch
    tok, model = _STATE["tokenizer"], _STATE["model"]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    # transformers 5.x returns a BatchEncoding; ask for a dict and pass it to generate as **inputs.
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()