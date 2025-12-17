import os
import json

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CHECKPOINT_DIR


def plot_training_loss(train_losses, val_losses, save_path="training_curves.png"):
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(train_losses, label="Train Loss", color="#2563eb")
    ax.plot(val_losses, label="Validation Loss", color="#dc2626")
    ax.set_xlabel("Evaluation Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves to {save_path}")


def plot_attention_weights(attention_matrix, src_tokens, tgt_tokens, save_path="attention.png"):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attention_matrix, cmap="Blues", aspect="auto")

    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right")
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens)

    ax.set_xlabel("Source Tokens")
    ax.set_ylabel("Target Tokens")
    ax.set_title("Attention Weights Heatmap")

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved attention heatmap to {save_path}")


def plot_bleu_comparison(greedy_scores, beam_scores, save_path="bleu_comparison.png"):
    fig, ax = plt.subplots(figsize=(8, 6))
    x = range(len(greedy_scores))
    width = 0.35

    ax.bar([i - width / 2 for i in x], greedy_scores, width, label="Greedy", color="#2563eb")
    ax.bar([i + width / 2 for i in x], beam_scores, width, label="Beam Search", color="#16a34a")

    ax.set_xlabel("Sentence Index")
    ax.set_ylabel("BLEU Score")
    ax.set_title("Greedy vs Beam Search BLEU Scores")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved BLEU comparison to {save_path}")


if __name__ == "__main__":
    sample_train = [2.8, 2.4, 2.1, 1.9, 1.7, 1.5, 1.3, 1.2, 1.1, 1.0]
    sample_val = [2.9, 2.5, 2.3, 2.1, 2.0, 1.9, 1.8, 1.7, 1.65, 1.6]
    plot_training_loss(sample_train, sample_val)
    print("Visualization module ready.")
