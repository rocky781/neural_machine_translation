import argparse
import os
import sys

import torch

from config import (
    CHECKPOINT_DIR,
    DEVICE,
    DROPOUT,
    N_EMBD,
    N_HEAD,
    N_LAYERS,
    SEED,
)
from model import Seq2SeqTransformer
from tokenizer import Tokenizer
from translate import translate, translate_beam
from prepare_data import prepare_dataset


def load_model_and_tokenizers():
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
        print(f"Loaded checkpoint from {ckpt_path}")
    else:
        print("Warning: No checkpoint found. Using untrained model.")

    return model, src_tokenizer, tgt_tokenizer


def interactive_mode(model, src_tokenizer, tgt_tokenizer, beam_width=3):
    print("\nNeural Machine Translation - Interactive Mode")
    print("English -> French")
    print("Type 'quit' to exit\n")

    while True:
        try:
            sentence = input("EN> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if sentence.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not sentence:
            continue

        greedy_result = translate(model, sentence, src_tokenizer, tgt_tokenizer)
        beam_result = translate_beam(
            model, sentence, src_tokenizer, tgt_tokenizer, beam_width
        )

        print(f"FR (greedy): {greedy_result}")
        print(f"FR (beam):   {beam_result}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Neural Machine Translation CLI")
    parser.add_argument(
        "--mode",
        choices=["interactive", "translate", "info"],
        default="interactive",
        help="Operation mode",
    )
    parser.add_argument("--text", type=str, help="Text to translate")
    parser.add_argument(
        "--beam-width", type=int, default=3, help="Beam search width"
    )

    args = parser.parse_args()

    if args.mode == "info":
        model, src_tok, tgt_tok = load_model_and_tokenizers()
        print(f"\nModel Parameters: {model.count_parameters():,}")
        print(f"Source Vocab Size: {len(src_tok)}")
        print(f"Target Vocab Size: {len(tgt_tok)}")
        print(f"Device: {DEVICE}")
        return

    model, src_tokenizer, tgt_tokenizer = load_model_and_tokenizers()

    if args.mode == "translate" and args.text:
        result = translate_beam(
            model, args.text, src_tokenizer, tgt_tokenizer, args.beam_width
        )
        print(result)
    else:
        interactive_mode(model, src_tokenizer, tgt_tokenizer, args.beam_width)


if __name__ == "__main__":
    main()
