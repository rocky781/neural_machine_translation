import torch
from torch.utils.data import DataLoader

from config import BATCH_SIZE, DEVICE, DROPOUT, N_EMBD, N_HEAD, N_LAYERS, SEED
from dataset import TranslationDataset, collate_fn
from evaluate import evaluate_translations
from model import Seq2SeqTransformer
from tokenizer import Tokenizer
from translate import translate, translate_beam
from prepare_data import prepare_dataset


def run_benchmark():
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

    print("=" * 60)
    print("Translation Benchmark (untrained model)")
    print("=" * 60)

    val_ds = TranslationDataset(val_path, src_tokenizer, tgt_tokenizer)

    references = []
    greedy_hypotheses = []
    beam_hypotheses = []

    sample_count = min(20, len(val_ds))
    for i in range(sample_count):
        item = val_ds.pairs[i]
        src_text, ref_text = item

        greedy_result = translate(model, src_text, src_tokenizer, tgt_tokenizer)
        beam_result = translate_beam(model, src_text, src_tokenizer, tgt_tokenizer, beam_width=3)

        references.append(ref_text)
        greedy_hypotheses.append(greedy_result)
        beam_hypotheses.append(beam_result)

    greedy_bleu, greedy_scores = evaluate_translations(references, greedy_hypotheses)
    beam_bleu, beam_scores = evaluate_translations(references, beam_hypotheses)

    print(f"\nGreedy Decoding BLEU: {greedy_bleu:.4f}")
    print(f"Beam Search BLEU:    {beam_bleu:.4f}")

    print(f"\nSample translations (first 5):")
    for i in range(min(5, sample_count)):
        print(f"\n  Source:     {val_ds.pairs[i][0]}")
        print(f"  Reference:  {references[i]}")
        print(f"  Greedy:     {greedy_hypotheses[i]}")
        print(f"  Beam(3):    {beam_hypotheses[i]}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    run_benchmark()
