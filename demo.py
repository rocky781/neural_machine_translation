import pickle
import os

import torch
from torch.utils.data import DataLoader

from config import (
    CHECKPOINT_DIR,
    DEVICE,
    DROPOUT,
    N_EMBD,
    N_HEAD,
    N_LAYERS,
    SEED,
)
from dataset import TranslationDataset, collate_fn
from evaluate import evaluate_translations
from model import Seq2SeqTransformer
from tokenizer import Tokenizer
from translate import translate, translate_beam
from prepare_data import prepare_dataset


def run_demo():
    torch.manual_seed(SEED)

    train_path, val_path = prepare_dataset()

    src_tokenizer = Tokenizer()
    tgt_tokenizer = Tokenizer()

    src_sentences, tgt_sentences = [], []
    for path in [train_path, val_path]:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    src_sentences.append(parts[0])
                    tgt_sentences.append(parts[1])

    src_tokenizer.build_vocab(src_sentences)
    tgt_tokenizer.build_vocab(tgt_sentences)

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_tokenizer),
        tgt_vocab_size=len(tgt_tokenizer),
        d_model=N_EMBD,
        num_heads=N_HEAD,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from {ckpt_path}")
    else:
        print("No checkpoint found. Using untrained model for demo.")

    test_sentences = [
        "Hello, how are you?",
        "I am a student.",
        "The weather is nice today.",
        "I love programming.",
        "Where is the library?",
        "She plays the piano.",
        "We are going to the park.",
        "The book is on the table.",
        "I want to travel the world.",
        "Good morning!",
    ]

    print("\n" + "=" * 60)
    print("Neural Machine Translation - English to French")
    print("=" * 60)

    references = []
    hypotheses = []

    ref_map = {}
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                ref_map[parts[0].strip()] = parts[1].strip()
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                ref_map[parts[0].strip()] = parts[1].strip()

    for sent in test_sentences:
        greedy_result = translate(model, sent, src_tokenizer, tgt_tokenizer)
        beam_result = translate_beam(model, sent, src_tokenizer, tgt_tokenizer, beam_width=3)

        ref = ref_map.get(sent, "N/A")
        references.append(ref)
        hypotheses.append(greedy_result)

        print(f"\n  Source:    {sent}")
        print(f"  Reference: {ref}")
        print(f"  Greedy:    {greedy_result}")
        print(f"  Beam(3):   {beam_result}")

    valid_refs = [r for r in references if r != "N/A"]
    valid_hyps = [h for r, h in zip(references, hypotheses) if r != "N/A"]

    if valid_refs:
        avg_bleu, _ = evaluate_translations(valid_refs, valid_hyps)
        print(f"\nAverage BLEU Score: {avg_bleu:.4f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    run_demo()
