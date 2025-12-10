import os
import json
import torch

from config import CHECKPOINT_DIR, DEVICE, DROPOUT, N_EMBD, N_HEAD, N_LAYERS, SEED
from model import Seq2SeqTransformer
from tokenizer import Tokenizer
from translate import translate
from prepare_data import prepare_dataset
from evaluate import evaluate_translations


def run_experiment(experiment_name, **overrides):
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

    d_model = overrides.get("d_model", N_EMBD)
    num_heads = overrides.get("num_heads", N_HEAD)
    num_layers = overrides.get("num_layers", N_LAYERS)
    dropout = overrides.get("dropout", DROPOUT)

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_tokenizer),
        tgt_vocab_size=len(tgt_tokenizer),
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    ).to(DEVICE)

    param_count = model.count_parameters()

    test_pairs = []
    with open(val_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            parts = line.strip().split("\t")
            if len(parts) == 2:
                test_pairs.append((parts[0], parts[1]))

    refs = [p[1] for p in test_pairs]
    hyps = [translate(model, p[0], src_tokenizer, tgt_tokenizer) for p in test_pairs]
    avg_bleu, _ = evaluate_translations(refs, hyps)

    result = {
        "experiment": experiment_name,
        "d_model": d_model,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dropout": dropout,
        "parameters": param_count,
        "bleu_score": avg_bleu,
    }

    print(f"{experiment_name}: params={param_count:,}, BLEU={avg_bleu:.4f}")
    return result


def run_all_experiments():
    print("=" * 60)
    print("Hyperparameter Experiments")
    print("=" * 60)

    results = []

    results.append(run_experiment("baseline", d_model=256, num_heads=8, num_layers=4))
    results.append(run_experiment("small_model", d_model=128, num_heads=4, num_layers=2))
    results.append(run_experiment("large_model", d_model=512, num_heads=8, num_layers=6))
    results.append(run_experiment("more_heads", d_model=256, num_heads=16, num_layers=4))
    results.append(run_experiment("deeper", d_model=256, num_heads=8, num_layers=8))
    results.append(run_experiment("high_dropout", d_model=256, num_heads=8, num_layers=4, dropout=0.3))

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to experiments/results.json")
    print("=" * 60)


if __name__ == "__main__":
    run_all_experiments()
