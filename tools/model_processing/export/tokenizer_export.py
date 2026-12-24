"""
Saves each model's tokenizer as a tokenizer.json file that the Rust app can load, and checks
that the saved file splits text into exactly the same token IDs as the original Hugging Face tokenizer.

Padding and truncation are switched off before saving. The app pads queries itself to the model's
context length, so the saved file must return only the real tokens.
"""

import os

from tokenizers import Tokenizer
from transformers import AutoTokenizer

# open_clip's CLIP-based models (MobileCLIP2) use the OpenAI CLIP tokenizer.
OPEN_CLIP_TOKENIZER_ID = "openai/clip-vit-base-patch16"

# Captions used to check the saved tokenizer. They cover English, French, and non-Latin scripts.
PARITY_CAPTIONS = [
    "a photo of an apple",
    "santa claus in a red coat",
    "une photo d'ours en peluche",
    "木と湖の写真",
]


def save_tokenizer(tokenizer_id: str, output_directory: str) -> str:
    """
    Writes the tokenizer as tokenizer.json, with padding and truncation switched off.

    :param tokenizer_id: the Hugging Face ID of the tokenizer, e.g. 'openai/clip-vit-base-patch16'
    :param output_directory: the folder to write tokenizer.json into. Must already exist.
    :return: the path to the saved tokenizer.json
    """
    hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    backend = hf_tokenizer.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()

    path = os.path.join(output_directory, "tokenizer.json")
    backend.save(path)
    print(f"Saved tokenizer: {path}")
    return path


def check_tokenizer(path: str, tokenizer_id: str) -> bool:
    """
    Confirms the saved tokenizer.json produces the same token IDs as the original tokenizer.

    The app loads this exact file, so this check covers what the app actually uses.

    :param path: the path to the saved tokenizer.json
    :param tokenizer_id: the Hugging Face ID of the original tokenizer
    :return: True only if every caption produces identical token IDs
    """
    reference = AutoTokenizer.from_pretrained(tokenizer_id)
    saved = Tokenizer.from_file(path)

    all_match = True
    for caption in PARITY_CAPTIONS:
        expected = reference(caption)["input_ids"]
        actual = saved.encode(caption).ids
        matches = expected == actual
        all_match = all_match and matches
        print(f"[{'Pass' if matches else 'Fail'}] tokens for '{caption}'")
        if not matches:
            print(f"    expected {expected}")
            print(f"    got      {actual}")

    return all_match