import re
from collections import Counter

from config import VOCAB_SIZE


PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


class Tokenizer:
    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self._built = False

    def _tokenize(self, text):
        text = text.lower().strip()
        text = re.sub(r"([.!?',])", r" \1 ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.split()

    def build_vocab(self, sentences):
        counter = Counter()
        for sent in sentences:
            tokens = self._tokenize(sent)
            counter.update(tokens)

        self.word2idx = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        most_common = counter.most_common(self.vocab_size - len(SPECIAL_TOKENS))
        for word, _ in most_common:
            self.word2idx[word] = len(self.word2idx)

        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self._built = True

    def encode(self, text, add_special=True):
        if not self._built:
            raise RuntimeError("Vocabulary not built yet. Call build_vocab first.")

        tokens = self._tokenize(text)
        indices = [self.word2idx.get(t, UNK_IDX) for t in tokens]

        if add_special:
            indices = [SOS_IDX] + indices + [EOS_IDX]

        return indices

    def decode(self, indices, skip_special=True):
        if not self._built:
            raise RuntimeError("Vocabulary not built yet. Call build_vocab first.")

        tokens = []
        for idx in indices:
            word = self.idx2word.get(idx, UNK_TOKEN)
            if skip_special and word in SPECIAL_TOKENS:
                continue
            tokens.append(word)

        text = " ".join(tokens)
        text = re.sub(r" ([.!?',])", r"\1", text)
        return text

    def __len__(self):
        return len(self.word2idx)
