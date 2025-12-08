import torch
from torch.utils.data import Dataset

from tokenizer import PAD_IDX, Tokenizer
from config import MAX_SEQ_LEN


class TranslationDataset(Dataset):
    def __init__(self, filepath, src_tokenizer, tgt_tokenizer, max_len=MAX_SEQ_LEN):
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
        self.pairs = []

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "\t" in line:
                    src, tgt = line.split("\t", 1)
                    self.pairs.append((src.strip(), tgt.strip()))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        src_ids = self.src_tokenizer.encode(src_text)
        tgt_ids = self.tgt_tokenizer.encode(tgt_text)

        src_ids = src_ids[: self.max_len]
        tgt_ids = tgt_ids[: self.max_len]

        return {
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


def collate_fn(batch):
    src_ids = [item["src_ids"] for item in batch]
    tgt_ids = [item["tgt_ids"] for item in batch]

    src_max = max(len(s) for s in src_ids)
    tgt_max = max(len(t) for t in tgt_ids)

    src_padded = torch.full((len(batch), src_max), PAD_IDX, dtype=torch.long)
    tgt_padded = torch.full((len(batch), tgt_max), PAD_IDX, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_ids, tgt_ids)):
        src_padded[i, : len(s)] = s
        tgt_padded[i, : len(t)] = t

    src_mask = (src_padded != PAD_IDX).unsqueeze(1).unsqueeze(2)

    return {
        "src": src_padded,
        "tgt": tgt_padded,
        "src_mask": src_mask,
    }
