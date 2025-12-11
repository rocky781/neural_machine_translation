import os
import json
import pickle

import torch

from config import CHECKPOINT_DIR, DEVICE, DROPOUT, N_EMBD, N_HEAD, N_LAYERS, SEED
from model import Seq2SeqTransformer
from tokenizer import Tokenizer
from prepare_data import prepare_dataset


def export_model(format="torchscript"):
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

    os.makedirs("exports", exist_ok=True)

    vocab_data = {
        "src_word2idx": src_tokenizer.word2idx,
        "tgt_word2idx": tgt_tokenizer.word2idx,
        "src_idx2word": {str(k): v for k, v in src_tokenizer.idx2word.items()},
        "tgt_idx2word": {str(k): v for k, v in tgt_tokenizer.idx2word.items()},
    }
    with open("exports/vocab.json", "w") as f:
        json.dump(vocab_data, f, indent=2, ensure_ascii=False)
    print("Saved vocabulary to exports/vocab.json")

    model_config = {
        "src_vocab_size": len(src_tokenizer),
        "tgt_vocab_size": len(tgt_tokenizer),
        "d_model": N_EMBD,
        "num_heads": N_HEAD,
        "num_layers": N_LAYERS,
        "dropout": DROPOUT,
    }
    with open("exports/model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)
    print("Saved model config to exports/model_config.json")

    torch.save(model.state_dict(), "exports/model_weights.pt")
    print("Saved model weights to exports/model_weights.pt")


if __name__ == "__main__":
    export_model()
