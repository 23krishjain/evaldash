"""Local model backends. Weights are downloaded from Hugging Face, no API key,
no account, no hosted inference: the model runs on this machine's CPU."""
import time


def transformers_generator(model_name, *, max_new_tokens=96, dtype='float32',
                           revision=None):
    """Greedy decoding with a causal LM. Returns (generate, settings)."""
    import os

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # torch defaults to one thread on some images, which halves throughput on a
    # two-core box. Use the cores that exist, and record how many were used so a
    # timing is reproducible.
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))

    torch_dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[dtype]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype,
                                                 revision=revision)
    model.eval()
    settings = {'backend': 'transformers', 'dtype': dtype, 'decoding': 'greedy',
                'max_new_tokens': max_new_tokens, 'device': 'cpu',
                'threads': torch.get_num_threads()}
    timings = []

    def generate(prompt):
        messages = [{'role': 'user', 'content': prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        ids = tokenizer(text, return_tensors='pt').input_ids
        started = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        generate.last_seconds = round(elapsed, 3)
        return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    generate.timings = timings
    return generate, settings
