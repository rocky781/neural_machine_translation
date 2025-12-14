import torch

from tokenizer import Tokenizer, PAD_IDX, SOS_IDX, EOS_IDX
from dataset import TranslationDataset, collate_fn
from model import Seq2SeqTransformer
from positional_encoding import PositionalEncoding
from attention import MultiHeadAttention
from encoder import Encoder
from decoder import Decoder
from evaluate import compute_bleu, evaluate_translations
from config import DEVICE


def test_tokenizer():
    tok = Tokenizer(vocab_size=500)
    sentences = ["Hello world", "I am a student", "The cat sat on the mat"]
    tok.build_vocab(sentences)

    encoded = tok.encode("Hello world")
    assert encoded[0] == SOS_IDX, "First token should be SOS"
    assert encoded[-1] == EOS_IDX, "Last token should be EOS"

    decoded = tok.decode(encoded)
    assert "hello" in decoded.lower(), "Decoded should contain 'hello'"

    print("[PASS] Tokenizer encode/decode")


def test_positional_encoding():
    pe = PositionalEncoding(d_model=64, max_len=100)
    x = torch.randn(2, 10, 64)
    out = pe(x)
    assert out.shape == (2, 10, 64), f"Expected (2, 10, 64), got {out.shape}"
    print("[PASS] Positional encoding shape")


def test_multi_head_attention():
    mha = MultiHeadAttention(d_model=64, num_heads=4)
    q = torch.randn(2, 10, 64)
    k = torch.randn(2, 8, 64)
    v = torch.randn(2, 8, 64)
    out = mha(q, k, v)
    assert out.shape == (2, 10, 64), f"Expected (2, 10, 64), got {out.shape}"
    print("[PASS] Multi-head attention shape")


def test_encoder():
    encoder = Encoder(num_layers=2, d_model=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    out = encoder(x)
    assert out.shape == (2, 10, 64), f"Expected (2, 10, 64), got {out.shape}"
    print("[PASS] Encoder output shape")


def test_decoder():
    decoder = Decoder(num_layers=2, d_model=64, num_heads=4)
    x = torch.randn(2, 8, 64)
    enc_out = torch.randn(2, 10, 64)
    out = decoder(x, enc_out)
    assert out.shape == (2, 8, 64), f"Expected (2, 8, 64), got {out.shape}"
    print("[PASS] Decoder output shape")


def test_seq2seq_model():
    model = Seq2SeqTransformer(
        src_vocab_size=100, tgt_vocab_size=120, d_model=64, num_heads=4, num_layers=2
    )
    src = torch.randint(0, 100, (2, 10))
    tgt = torch.randint(0, 120, (2, 8))
    logits = model(src, tgt)
    assert logits.shape == (2, 8, 120), f"Expected (2, 8, 120), got {logits.shape}"
    print("[PASS] Seq2Seq model forward pass")

    param_count = model.count_parameters()
    assert param_count > 0, "Model should have parameters"
    print(f"[PASS] Model has {param_count:,} parameters")


def test_bleu_score():
    ref = "the cat sat on the mat"
    hyp = "the cat sat on the mat"
    score = compute_bleu(ref, hyp)
    assert score > 0.9, f"Perfect match should have high BLEU, got {score}"
    print(f"[PASS] BLEU perfect match: {score:.4f}")

    hyp2 = "a dog stood on the floor"
    score2 = compute_bleu(ref, hyp2)
    assert score2 < score, "Different sentence should score lower"
    print(f"[PASS] BLEU different sentence: {score2:.4f}")


def test_collate_fn():
    tok = Tokenizer(vocab_size=500)
    tok.build_vocab(["hello world", "foo bar baz"])

    batch = [
        {"src_ids": torch.tensor([1, 4, 5, 2]), "tgt_ids": torch.tensor([1, 6, 2]),
         "src_text": "hello", "tgt_text": "bonjour"},
        {"src_ids": torch.tensor([1, 7, 8, 9, 2]), "tgt_ids": torch.tensor([1, 10, 11, 2]),
         "src_text": "goodbye", "tgt_text": "au revoir"},
    ]

    result = collate_fn(batch)
    assert result["src"].shape[0] == 2, "Batch size should be 2"
    assert result["tgt"].shape[0] == 2, "Batch size should be 2"
    print("[PASS] Collate function produces correct batch")


def test_model_mask():
    model = Seq2SeqTransformer(
        src_vocab_size=50, tgt_vocab_size=50, d_model=32, num_heads=4, num_layers=1
    )
    tgt = torch.tensor([[1, 5, 6, 7, 2, 0, 0]])
    mask = model.make_tgt_mask(tgt)
    assert mask.shape[-1] == tgt.shape[-1], "Mask should match target length"
    assert mask.shape[-2] == tgt.shape[-1], "Mask should be square"
    print("[PASS] Target mask generation")


def run_all_tests():
    print("=" * 50)
    print("Running Neural Machine Translation Tests")
    print("=" * 50)

    test_tokenizer()
    test_positional_encoding()
    test_multi_head_attention()
    test_encoder()
    test_decoder()
    test_seq2seq_model()
    test_bleu_score()
    test_collate_fn()
    test_model_mask()

    print("=" * 50)
    print("All tests passed!")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
