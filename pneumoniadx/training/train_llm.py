"""Fine-tune Llama-3 with PEFT/LoRA (QLoRA 4-bit on a Colab T4) to draft
radiology reports from clinical history + AI evidence (FYP-2, Objective 3).

    python -m pneumoniadx.training.train_llm --epochs 2 --batch-size 4 --grad-accum 4

Data: jsonl produced by ``python -m pneumoniadx.data.chexpert_plus``
(or, optionally, ``python -m pneumoniadx.data.iu_xray``).
A minimal custom loop is used on purpose (no dependence on TRL/Trainer API changes).
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pneumoniadx.common import config as C
from pneumoniadx.evaluation.text_metrics import rouge_l_f1
from pneumoniadx.models.llm import add_lora, build_prompt, generate_text, load_llm


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class SFTDataset(Dataset):
    """prompt + target tokens; loss only on the target (prompt tokens = -100)."""

    def __init__(self, rows, tok, max_len=512):
        self.items = []
        for r in rows:
            p = tok(build_prompt(r["indication"], r["prob"], r["region"] or None),
                    add_special_tokens=True)["input_ids"]
            t = tok(r["target"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p + t)[:max_len]
            labels = ([-100] * len(p) + t)[:max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):
    def collate(batch):
        n = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (a, b) in enumerate(batch):
            ids[i, :len(a)] = torch.tensor(a); lab[i, :len(b)] = torch.tensor(b); att[i, :len(a)] = 1
        return ids, att, lab
    return collate


@torch.no_grad()
def eval_loss(model, dl, device):
    model.eval(); tot, n = 0.0, 0
    for ids, att, lab in dl:
        out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
        tot += out.loss.item(); n += 1
    return tot / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=C.LLM_BASE_MODEL)
    ap.add_argument("--data", default=str(C.CHEXPLUS_REPORTS_DIR),
                    help="folder with train/val/test .jsonl (CheXpert Plus reports; "
                         "IU X-Ray records from data/iu_xray.py also work)")
    ap.add_argument("--out", default=str(C.LLM_ADAPTER_DIR))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--eval-samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    C.ensure_dirs()
    from pathlib import Path
    data = Path(a.data)
    train_rows, val_rows, test_rows = (read_jsonl(data / f"{s}.jsonl") for s in ("train", "val", "test"))
    if a.max_train:
        train_rows = train_rows[:a.max_train]

    model, tok = load_llm(a.base, adapter=None, four_bit="auto")
    model = add_lora(model)
    device = next(model.parameters()).device
    col = make_collate(tok.pad_token_id)
    tr = DataLoader(SFTDataset(train_rows, tok, a.max_len), batch_size=a.batch_size, shuffle=True, collate_fn=col)
    va = DataLoader(SFTDataset(val_rows, tok, a.max_len), batch_size=a.batch_size, collate_fn=col)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_steps = max(1, a.epochs * len(tr) // a.grad_accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps + 1,
                                                pct_start=0.1, anneal_strategy="cos")
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, step = float("inf"), 0
    for ep in range(a.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        for i, (ids, att, lab) in enumerate(tr):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids.to(device), attention_mask=att.to(device),
                             labels=lab.to(device)).loss / a.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % a.grad_accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if step < total_steps:
                    sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"ep{ep} step{step} loss={loss.item() * a.grad_accum:.4f}", flush=True)
        vl = eval_loss(model, va, device)
        print(f"epoch {ep}: val_loss={vl:.4f}")
        if vl < best:
            best = vl
            model.save_pretrained(a.out)
            print("saved adapter ->", a.out)

    # ---- sample generations on the test split -----------------------------------
    from pneumoniadx.data.text_preprocess import asserted_concepts, PNEUMONIA_SUPPORT
    rows = test_rows[:a.eval_samples]
    samples, rouge, agree = [], [], []
    for r in rows:
        prompt = build_prompt(r["indication"], r["prob"], r["region"] or None)
        gen = generate_text(model, tok, prompt)
        rouge.append(rouge_l_f1(r["target"], gen))
        says_pneu = bool(asserted_concepts(gen, "finding") & PNEUMONIA_SUPPORT)
        agree.append(says_pneu == (r["prob"] >= 0.5))
        samples.append({"uid": r["uid"], "prob": r["prob"], "reference": r["target"], "generated": gen})
    summary = {"val_loss_best": best, "rouge_l_f1_mean": float(np.mean(rouge)) if rouge else None,
               "pneumonia_claim_agrees_with_evidence": float(np.mean(agree)) if agree else None,
               "n_eval": len(rows)}
    print(summary)
    (C.OUTPUT_DIR / "llm_eval.json").write_text(json.dumps({"summary": summary, "samples": samples}, indent=2))


if __name__ == "__main__":
    main()
