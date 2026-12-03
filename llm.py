"""Shared LLM with one chat() helper, used by the router, supervisor and every agent.

LLM_BACKEND (config.py) picks where the model runs:
  - "transformers": Qwen2.5-3B-Instruct is loaded ONCE into this process (~6 GB).
  - "openai": each chat is an HTTP call to a local OpenAI-compatible server, so
    the four A2A agent processes share one model instead of loading it four times.
"""

import json
import urllib.request

from config import LLM_BACKEND, LLM_MODEL, MAX_NEW_TOKENS, OPENAI_BASE_URL

_tokenizer = None
_model = None


def _load():
    """Lazy-load the tokenizer + model on first use (transformers backend only)."""
    global _tokenizer, _model
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading LLM: {LLM_MODEL} ...")
        _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        _model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            torch_dtype="auto",
            device_map="auto",  # uses GPU if available (needs `accelerate`)
        )
        print("LLM ready on:", _model.device)
    return _tokenizer, _model


def _chat_openai(messages, max_new_tokens, temperature):
    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def chat(system, user, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0):
    """Run one chat turn through the instruct model. Returns the reply text.

    temperature=0.0 -> deterministic (greedy), which is what we want for both
    routing and grounded answers.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if LLM_BACKEND == "openai":
        return _chat_openai(messages, max_new_tokens, temperature)

    import torch

    tokenizer, model = _load()
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        output = model.generate(**inputs, **gen_kwargs)

    # Strip the prompt tokens, keep only what the model generated.
    generated = output[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
