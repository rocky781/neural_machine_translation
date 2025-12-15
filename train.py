import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DEVICE,
    DROPOUT,
    EVAL_INTERVAL,
    EVAL_ITERS,
    LEARNING_RATE,
    MAX_ITERS,
    N_EMBD,
    N_HEAD,
    N_LAYERS,
    SEED,
    WARMUP_STEPS,
)
from dataset import TranslationDataset, collate_fn
from model import Seq2SeqTransformer
from tokenizer import PAD_IDX, Tokenizer
from utils import LabelSmoothingLoss, WarmupScheduler
from prepare_data import prepare_dataset


def load_data(train_path, val_path):
    src_tokenizer = Tokenizer()
    tgt_tokenizer = Tokenizer()

    src_sentences = []
    tgt_sentences = []
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                src_sentences.append(parts[0])
                tgt_sentences.append(parts[1])

    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                src_sentences.append(parts[0])
                tgt_sentences.append(parts[1])

    src_tokenizer.build_vocab(src_sentences)
    tgt_tokenizer.build_vocab(tgt_sentences)

    train_ds = TranslationDataset(train_path, src_tokenizer, tgt_tokenizer)
    val_ds = TranslationDataset(val_path, src_tokenizer, tgt_tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    return train_loader, val_loader, src_tokenizer, tgt_tokenizer


@torch.no_grad()
def evaluate(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in val_loader:
        src = batch["src"].to(DEVICE)
        tgt = batch["tgt"].to(DEVICE)
        src_mask = batch["src_mask"].to(DEVICE)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        logits = model(src, tgt_input, src_mask)
        loss = criterion(logits, tgt_output)
        total_loss += loss.item()
        num_batches += 1

    model.train()
    return total_loss / max(num_batches, 1)


def train():
    torch.manual_seed(SEED)

    train_path, val_path = prepare_dataset()
    train_loader, val_loader, src_tok, tgt_tok = load_data(train_path, val_path)

    print(f"Source vocab size: {len(src_tok)}")
    print(f"Target vocab size: {len(tgt_tok)}")

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_tok),
        tgt_vocab_size=len(tgt_tok),
        d_model=N_EMBD,
        num_heads=N_HEAD,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Training on: {DEVICE}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9
    )
    scheduler = WarmupScheduler(optimizer, N_EMBD, WARMUP_STEPS)
    criterion = LabelSmoothingLoss(len(tgt_tok), PAD_IDX)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    model.train()
    step = 0
    best_val_loss = float("inf")

    while step < MAX_ITERS:
        for batch in train_loader:
            if step >= MAX_ITERS:
                break

            src = batch["src"].to(DEVICE)
            tgt = batch["tgt"].to(DEVICE)
            src_mask = batch["src_mask"].to(DEVICE)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            logits = model(src, tgt_input, src_mask)
            loss = criterion(logits, tgt_output)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step % EVAL_INTERVAL == 0:
                val_loss = evaluate(model, val_loader, criterion)
                print(
                    f"Step {step}: train_loss={loss.item():.4f}, val_loss={val_loss:.4f}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
                    torch.save(
                        {
                            "step": step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "val_loss": val_loss,
                            "src_vocab_size": len(src_tok),
                            "tgt_vocab_size": len(tgt_tok),
                        },
                        ckpt_path,
                    )
                    print(f"  -> Saved best model (val_loss={val_loss:.4f})")

            step += 1

    final_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "src_vocab_size": len(src_tok),
            "tgt_vocab_size": len(tgt_tok),
        },
        final_path,
    )
    print(f"Training complete. Final model saved to {final_path}")

    return model, src_tok, tgt_tok


if __name__ == "__main__":
    train()
