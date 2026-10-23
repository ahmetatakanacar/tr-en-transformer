import os
import json
import torch
from torch import nn
import sacrebleu
from data.loader import make_loader
from model import TranslationTransformer
from decode import greedy_decode
from tokenizer import Tokenizer, PAD

device = "cuda" if torch.cuda.is_available() else "cpu"

MAX_TOKENS = 8192        
ACCUM_STEPS = 3          
EPOCHS = 5
WARMUP = 4000
D_MODEL = 512
DROPOUT = 0.2
LABEL_SMOOTHING = 0.1
CLIP_NORM = 1.0
KEEP_LAST = 5
CHECKPOINT_DIR = "checkpoints"
MODEL_PATH = f"{CHECKPOINT_DIR}/model.pt"
INIT_FROM = "checkpoints_v2/model_avg.pt" 
START_STEP = 23700
FINETUNE_WARMUP = 500

tokenizer = Tokenizer()
train_dataloader = make_loader("train", MAX_TOKENS, shuffle=True)
valid_dataloader = make_loader("valid", MAX_TOKENS, shuffle=False)

with open("data/processed/valid.en", encoding="utf-8") as f:
    valid_refs = f.read().split("\n")[:-1]

valid_refs = [valid_refs[i] for batch in valid_dataloader.batch_sampler for i in batch]

def noam(step):
    step = max(step, 1)
    return D_MODEL ** -0.5 * min(step ** -0.5, step * WARMUP ** -1.5)

def lr_lambda(step):

    if INIT_FROM is None:
        return noam(step)
    return noam(START_STEP + step) * min(1.0, (step + 1) / FINETUNE_WARMUP)

def train_step(model, dataloader, loss_fn, optimizer, scheduler, device):

    model.train()
    train_loss = 0
    optimizer.zero_grad()

    for i, (src, tgt_in, tgt_out) in enumerate(dataloader):
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(src, tgt_in)
        loss = loss_fn(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        train_loss += loss.item()

        (loss / ACCUM_STEPS).backward()

        if (i + 1) % ACCUM_STEPS == 0:

            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            step = scheduler.last_epoch
            if step % 100 == 0:
                print(f"  step {step} | loss {loss.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e}")

    train_loss /= len(dataloader)
    return train_loss

def test_step(model, dataloader, loss_fn, refs, device):

    model.eval()
    test_loss = 0
    hyps = []

    with torch.inference_mode():
        for src, tgt_in, tgt_out in dataloader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(src, tgt_in)
                out = greedy_decode(model, src)
            loss = loss_fn(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            test_loss += loss.item()

            hyps += [tokenizer.decode(ids) for ids in out.tolist()]

    test_loss /= len(dataloader)
    test_bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return test_loss, test_bleu, hyps

def train(model, train_dataloader, valid_dataloader, optimizer, scheduler, loss_fn, epochs, device):

    results = {"train_loss": [], "valid_loss": [], "valid_bleu": []}
    best_bleu = 0
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    for epoch in range(epochs):

        train_loss = train_step(model, train_dataloader, loss_fn, optimizer, scheduler, device)
        valid_loss, valid_bleu, hyps = test_step(model, valid_dataloader, loss_fn, valid_refs, device)

        print(f"epoch {epoch} | "
              f"train_loss: {train_loss:.4f} | "
              f"valid_loss: {valid_loss:.4f} valid_bleu: {valid_bleu:.2f}")
        mid = len(hyps) // 2
        print(f"HYP: {hyps[mid]}\nREF: {valid_refs[mid]}")

        results["train_loss"].append(train_loss)
        results["valid_loss"].append(valid_loss)
        results["valid_bleu"].append(valid_bleu)
        with open("results/history.json", "w") as f:
            json.dump(results, f, indent=2)

        torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/epoch_{epoch:02d}.pt")
        old = f"{CHECKPOINT_DIR}/epoch_{epoch - KEEP_LAST:02d}.pt"
        if os.path.exists(old):
            os.remove(old)

        if valid_bleu > best_bleu:
            best_bleu = valid_bleu
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"model saved: {MODEL_PATH} (bleu {best_bleu:.2f})")

    return results

if __name__ == "__main__":

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model = TranslationTransformer(vocab_size=tokenizer.vocab_size, dropout=DROPOUT).to(device)
    if INIT_FROM:
        model.load_state_dict(torch.load(INIT_FROM, map_location=device))
        print("initialized from", INIT_FROM)

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    results = train(
        model,
        train_dataloader,
        valid_dataloader,
        optimizer,
        scheduler,
        loss_fn,
        epochs=EPOCHS,
        device=device,
    )

    print(f"done, best valid bleu: {max(results['valid_bleu']):.2f}")