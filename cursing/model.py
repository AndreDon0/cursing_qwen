"""One chat format for annotation, response-only SFT, evaluation, and live demo."""

from cursing.fetch import BASE

SYSTEM = (
    "Перефразируй игровую фразу как короткую эмоциональную реплику в чате Dota 2 "
    "с русским матом. Сохрани смысл и игровой жаргон. Без оскорблений людей. "
    "Только реплика в одну строку."
)
TEACHER = (
    "Очисти короткую реплику из Dota 2. Заменяй мат обычными словами, сохрани смысл, лицо, "
    "игровой сленг и вопрос. Верни только одну фразу. "
    "Если это личное оскорбление, угроза, упомянут ник или смысл неясен, верни 0.\n"
    "бля просели фпс → Просели фпс.\n"
    "я проебал свой лайн → Я проиграл свой лайн.\n"
    "нахуй мне эти варды → Зачем мне эти варды?\n"
    "наш мидер говно → 0\n"
    "пиздец как долго фармить → Очень долго фармить.\n"
    "охуенный был замес → Крутой был замес.\n"
    "похуй на руну → Всё равно на руну.\n"
    "ебать какой хук → Вот это хук!"
)


def load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        raise ValueError("Model requires an explicit pad token")
    return tokenizer


def load_base(device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": device},
    )
    return model.eval()


def prompt(tokenizer, text, system=SYSTEM):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def decode(model, tokenizer, texts, system=SYSTEM, max_new=40, temperature=0.0):
    messages = [prompt(tokenizer, text, system) for text in texts]
    return generate(model, tokenizer, messages, max_new, temperature)


def decode_chat(model, tokenizer, messages, system):
    formatted = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, *messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    return generate(model, tokenizer, [formatted], max_new=100, temperature=0.8)[0]


def generate(model, tokenizer, messages, max_new, temperature):
    import torch

    inputs = tokenizer(messages, add_special_tokens=False, return_tensors="pt", padding=True).to(
        model.device
    )
    params = {
        "max_new_tokens": max_new,
        "use_cache": True,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": [tokenizer.eos_token_id, tokenizer.pad_token_id],
    }
    if temperature > 0:
        params.update(temperature=temperature, top_k=20, top_p=0.9)
    else:
        params.update(temperature=None, top_k=None, top_p=None)
    with torch.inference_mode():
        output = model.generate(**inputs, **params)[:, inputs["input_ids"].shape[1] :]
    return tokenizer.batch_decode(output, skip_special_tokens=True)
