import os
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from dataset import get_dataloaders, PAD_IDX, SOS_IDX, EOS_IDX
from transformer import Transformer


def get_noam_scheduler(optimizer, d_model: int, warmup_steps: int = 4000):
    """Original Transformer learning rate schedule: linear warmup then inverse sqrt decay."""
    def lr_lambda(step: int):
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

    return LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def greedy_decode(model, sentence: str, tok_en, tok_fr, device, max_len: int = 64):
    """Translates a single English string into French using greedy autoregressive decoding."""
    model.eval()

    src_ids = [SOS_IDX] + tok_en.encode(sentence).ids[: max_len - 2] + [EOS_IDX]
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)  # [1, src_len]
    src_mask = model.encoder.make_src_mask(src, PAD_IDX)

    enc_out = model.encoder(src, src_mask)

    # Start target sequence with [SOS]
    tgt_ids = [SOS_IDX]
    for _ in range(max_len):
        tgt = torch.tensor(tgt_ids, dtype=torch.long, device=device).unsqueeze(0)
        tgt_mask = model.decoder.make_tgt_mask(tgt, PAD_IDX)

        logits = model.decoder(tgt, enc_out, src_mask, tgt_mask)
        next_token = logits[:, -1, :].argmax(dim=-1).item()
        tgt_ids.append(next_token)

        if next_token == EOS_IDX:
            break

    # Strip special tokens before decoding back to French text
    clean_ids = [idx for idx in tgt_ids if idx not in (PAD_IDX, SOS_IDX, EOS_IDX)]
    return tok_fr.decode(clean_ids)


def train_epoch(model, loader, optimizer, scheduler, criterion, device, grad_clip: float = 1.0):
    model.train()
    total_loss = 0.0

    for step, (src, tgt) in enumerate(loader):
        src, tgt = src.to(device), tgt.to(device)

        # Teacher forcing: input is [SOS ... token_n], target is [token_1 ... EOS]
        tgt_input = tgt[:, :-1]
        tgt_expected = tgt[:, 1:]

        optimizer.zero_grad()
        logits = model(src, tgt_input)

        # Flatten batch and sequence dimensions for CrossEntropyLoss
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_expected.reshape(-1),
        )
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (step + 1) % 200 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"  Step {step + 1}/{len(loader)} | Loss: {loss.item():.4f} | LR: {current_lr:.6f}")

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_expected = tgt[:, 1:]

        logits = model(src, tgt_input)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_expected.reshape(-1),
        )
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Hyperparameters (adjust d_model=256, num_layers=3 if training on a single/smaller GPU)
    BATCH_SIZE = 32
    MAX_LEN = 128
    D_MODEL = 512
    NUM_LAYERS = 6
    NUM_HEADS = 8
    D_FF = 2048
    DROPOUT = 0.1
    EPOCHS = 15
    WARMUP_STEPS = 4000

    train_loader, val_loader, tok_en, tok_fr = get_dataloaders(
        data_dir="./opus_en_fr_data",
        batch_size=BATCH_SIZE,
        max_len=MAX_LEN,
    )

    model = Transformer(
        src_vocab_size=tok_en.get_vocab_size(),
        tgt_vocab_size=tok_fr.get_vocab_size(),
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=DROPOUT,
        pad_idx=PAD_IDX,
    ).to(device)

    # Adam hyperparameters from "Attention Is All You Need"
    optimizer = Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_noam_scheduler(optimizer, d_model=D_MODEL, warmup_steps=WARMUP_STEPS)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)

    os.makedirs("checkpoints", exist_ok=True)
    best_val_loss = float("inf")
    sample_sentence = "The king walked slowly into the great hall."

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - start_time

        sample_translation = greedy_decode(model, sample_sentence, tok_en, tok_fr, device)

        print(f"\nEpoch {epoch:02d}/{EPOCHS:02d} ({elapsed:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  EN: {sample_sentence}")
        print(f"  FR: {sample_translation}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                "checkpoints/best_transformer.pt",
            )
            print("  -> Saved new best checkpoint to checkpoints/best_transformer.pt\n")


if __name__ == "__main__":
    main()