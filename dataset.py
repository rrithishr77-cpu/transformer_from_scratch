import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Special tokens required for seq2seq Transformers
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[SOS]", "[EOS]"]
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3


def train_or_load_tokenizer(dataset_split, lang, save_path, vocab_size=16000):
    if os.path.exists(save_path):
        return Tokenizer.from_file(save_path)

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)

    def batch_iterator():
        for item in dataset_split:
            yield item["translation"][lang]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    tokenizer.save(save_path)
    return tokenizer


class TranslationDataset(Dataset):
    def __init__(self, hf_split, tok_en, tok_fr, max_len=128):
        self.data = hf_split
        self.tok_en = tok_en
        self.tok_fr = tok_fr
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pair = self.data[idx]["translation"]
        src_ids = self.tok_en.encode(pair["en"]).ids[: self.max_len - 2]
        tgt_ids = self.tok_fr.encode(pair["fr"]).ids[: self.max_len - 2]

        src_tensor = torch.tensor([SOS_IDX] + src_ids + [EOS_IDX], dtype=torch.long)
        tgt_tensor = torch.tensor([SOS_IDX] + tgt_ids + [EOS_IDX], dtype=torch.long)
        return src_tensor, tgt_tensor


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)
    return src_padded, tgt_padded


def get_dataloaders(data_dir="./opus_en_fr_data", batch_size=32, max_len=128):
    dataset = load_from_disk(data_dir)

    tok_en = train_or_load_tokenizer(dataset["train"], "en", "tokenizer_en.json")
    tok_fr = train_or_load_tokenizer(dataset["train"], "fr", "tokenizer_fr.json")

    train_ds = TranslationDataset(dataset["train"], tok_en, tok_fr, max_len)
    val_ds = TranslationDataset(dataset["test"], tok_en, tok_fr, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, tok_en, tok_fr


if __name__ == "__main__":
    train_loader, val_loader, tok_en, tok_fr = get_dataloaders()
    src, tgt = next(iter(train_loader))
    print(f"English vocab size: {tok_en.get_vocab_size()}")
    print(f"French vocab size:  {tok_fr.get_vocab_size()}")
    print(f"Batch src shape:    {src.shape}")  # [batch_size, max_src_len_in_batch]
    print(f"Batch tgt shape:    {tgt.shape}")  # [batch_size, max_tgt_len_in_batch]