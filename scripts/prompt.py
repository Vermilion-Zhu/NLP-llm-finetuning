import json


ASSISTANT_END = "<|im_end|>"
IGNORE_INDEX = -100


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def stop_token_ids(tokenizer):
    end_id = tokenizer.convert_tokens_to_ids(ASSISTANT_END)
    if end_id is None or tokenizer.convert_ids_to_tokens(end_id) != ASSISTANT_END:
        raise ValueError(f"The tokenizer needs the {ASSISTANT_END} token")
    return list(dict.fromkeys([end_id, tokenizer.eos_token_id]))


def encode_example(tokenizer, example):
    messages = example["messages"]
    prompt = render_prompt(tokenizer, messages[:2])
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(messages[2]["content"], add_special_tokens=False)
    if set(answer_ids).intersection(tokenizer.all_special_ids):
        raise ValueError("Assistant JSON contains tokenizer control tokens")
    target_ids = answer_ids + [stop_token_ids(tokenizer)[0]]
    return {"input_ids": prompt_ids + target_ids, "labels": [IGNORE_INDEX] * len(prompt_ids) + target_ids}


def encoding_preview(tokenizer, encoded):
    prompt_ids = [token for token, label in zip(encoded["input_ids"], encoded["labels"]) if label == IGNORE_INDEX]
    target_ids = [label for label in encoded["labels"] if label != IGNORE_INDEX]
    return {
        "prompt_tokens": len(prompt_ids),
        "supervised_tokens": len(target_ids),
        "prompt_text": tokenizer.decode(prompt_ids, clean_up_tokenization_spaces=False),
        "supervised_text": tokenizer.decode(target_ids, clean_up_tokenization_spaces=False),
        "end_token_id": target_ids[-1],
    }


def benchmark_messages(row, system_text, user_format):
    turns = row["question"]
    if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0]["role"] != "user":
        raise ValueError(f"{row['id']}: expected one user turn")
    before_tools, remainder = user_format.split("<原始工具定义数组的紧凑JSON序列化>")
    between, after_request = remainder.split("<原始query，不改写>")
    tools = json.dumps(row["function"], ensure_ascii=False, separators=(",", ":"))
    request = turns[0][0]["content"]
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": before_tools + tools + between + request + after_request},
    ]
