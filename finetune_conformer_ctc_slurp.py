#!/usr/bin/env python3
"""
Fine-tune NVIDIA Conformer-CTC Small (~13M parameters, NeMo) on SLURP transcripts (single GPU).

Unlike WavLM, this checkpoint is already an English ASR model: it comes with a trained CTC
head and a SentencePiece tokenizer. Both are kept, so no new head or vocabulary is created.

Setup
-----
    pip install "nemo_toolkit[asr]" "torch<2.16" soundfile jiwer tqdm   # NeMo 3.1.0 breaks on torch 2.16
    git clone https://github.com/pswietojanski/slurp
    cd slurp && bash scripts/download_audio.sh      # audio/slurp_real, audio/slurp_synth

Train
-----
    python finetune_conformer_ctc_slurp.py --slurp_dir slurp --output_dir exp/conformer_ctc

    # quick check of the whole pipeline first
    python finetune_conformer_ctc_slurp.py --slurp_dir slurp --output_dir exp/debug --limit 64 --epochs 2

    # continue an interrupted run (same arguments + --resume)
    python finetune_conformer_ctc_slurp.py --slurp_dir slurp --output_dir exp/conformer_ctc --resume

Outputs
-------
    output_dir/best_ctc.nemo    best dev-WER model: encoder + CTC head + tokenizer
    output_dir/encoder.pt       same weights WITHOUT the CTC head -> use for SLU, see load_encoder()
    output_dir/last.pt          training state for --resume
    output_dir/test_predictions.jsonl, test_metrics.json
"""

import argparse
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecCTCModelBPE
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SAMPLE_RATE = 16_000


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """SLURP text is already lowercase words; this cleans up the few exceptions."""
    text = text.lower().replace("\u2019", "'")
    text = text.replace("n9ne", "nine")                       # the artist "tech n9ne"
    text = text.replace("@", " at ").replace("&", " and ")    # as spoken
    text = text.replace(".", "")                              # "i. b. m." -> "i b m"
    text = re.sub(r"[^a-z' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(slurp_dir: Path, split: str, mic: str = "all", limit: int = 0) -> list[dict]:
    """One item per recording (an utterance usually has several recordings)."""
    manifest = slurp_dir / "dataset" / "slurp" / f"{split}.jsonl"
    audio_dir = slurp_dir / "audio" / ("slurp_synth" if "synthetic" in split else "slurp_real")
    items, missing = [], 0
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            text = normalize_text(ex["sentence"])
            if not text:
                continue
            for rec in ex["recordings"]:
                is_headset = "-headset" in rec["file"]
                if (mic == "headset" and not is_headset) or (mic == "far" and is_headset):
                    continue
                path = audio_dir / rec["file"]
                if not path.exists():
                    missing += 1
                    continue
                items.append({
                    "path": str(path), "file": rec["file"], "text": text,
                    "mic": "headset" if is_headset else "far",
                })
    if missing:
        print(f"WARNING: {split}: {missing} recordings listed in the manifest were not found in {audio_dir}")
    if not items:
        raise SystemExit(f"No audio found for '{split}' in {audio_dir}. Check --slurp_dir and the audio download.")
    if limit:
        items = random.Random(0).sample(items, min(limit, len(items)))
    return items


def add_durations(items: list[dict], cache_file: Path) -> None:
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [it["path"] for it in items if it["path"] not in cache]
    if todo:
        with ThreadPoolExecutor(16) as pool:
            durations = pool.map(lambda p: sf.info(p).duration, todo)
            cache.update(zip(todo, tqdm(durations, total=len(todo), desc="reading durations")))
        cache_file.write_text(json.dumps(cache))
    for it in items:
        it["duration"] = cache[it["path"]]


def add_token_ids(items: list[dict], tokenizer) -> None:
    for it in items:
        it["ids"] = tokenizer.text_to_ids(it["text"])


class SlurpDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        wav, sr = sf.read(item["path"], dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa  # only needed if some file is not 16 kHz
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
        return {"wav": wav, "ids": item["ids"], "index": i}



def collate(batch):
    """Pad raw audio and token ids. Log-mel features are computed inside the model, on the GPU."""
    wav_len = torch.tensor([len(b["wav"]) for b in batch])
    ids_len = torch.tensor([len(b["ids"]) for b in batch])
    wavs = torch.zeros(len(batch), int(wav_len.max()))
    ids = torch.zeros(len(batch), int(ids_len.max()), dtype=torch.long)
    for row, b in enumerate(batch):
        wavs[row, : len(b["wav"])] = torch.from_numpy(b["wav"])
        ids[row, : len(b["ids"])] = torch.tensor(b["ids"])
    return {"wavs": wavs, "wav_len": wav_len, "ids": ids, "ids_len": ids_len,
            "index": [b["index"] for b in batch]}


def make_batches(items, max_seconds, max_size, seed=None):
    """Group similar lengths; every batch holds at most `max_seconds` of PADDED audio."""
    rng = random.Random(seed)
    # A little noise on the sort key gives different batches each epoch.
    key = [it["duration"] * (rng.uniform(0.9, 1.1) if seed is not None else 1.0) for it in items]
    batches, cur, longest = [], [], 0.0
    for i in sorted(range(len(items)), key=key.__getitem__):
        new_longest = max(longest, items[i]["duration"])
        if cur and (len(cur) == max_size or new_longest * (len(cur) + 1) > max_seconds):
            batches.append(cur)
            cur, new_longest = [], items[i]["duration"]
        cur.append(i)
        longest = new_longest
    if cur:
        batches.append(cur)
    if seed is not None:
        rng.shuffle(batches)
    return batches


def make_loader(items, batches, workers):
    return DataLoader(SlurpDataset(items), batch_sampler=batches, collate_fn=collate,
                      num_workers=workers, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def load_model(name_or_path: str, device) -> EncDecCTCModelBPE:
    """A local .nemo file, or a pretrained name from Hugging Face / NGC."""
    if name_or_path.endswith(".nemo"):
        model = EncDecCTCModelBPE.restore_from(name_or_path, map_location=device)
    else:
        model = EncDecCTCModelBPE.from_pretrained(name_or_path, map_location=device)
    return model.to(device)


def run_model(model, batch, device, amp_dtype):
    """Returns log-probs [B, T, vocab + 1] and the number of valid frames per item."""
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        log_probs, frames, _ = model(
            input_signal=batch["wavs"].to(device, non_blocking=True),
            input_signal_length=batch["wav_len"].to(device, non_blocking=True),
        )
    return log_probs.float(), frames


def blank_id(model) -> int:
    return model.decoder.num_classes_with_blank - 1       # NeMo puts the CTC blank LAST


def save_encoder(model, path: Path) -> None:
    torch.save({
        "preprocessor_cfg": OmegaConf.to_container(model.cfg.preprocessor, resolve=True),
        "encoder_cfg": OmegaConf.to_container(model.cfg.encoder, resolve=True),
        "preprocessor": model.preprocessor.state_dict(),
        "encoder": model.encoder.state_dict(),
    }, path)


def load_encoder(path, device="cpu"):
    """For SLU. Returns (preprocessor, encoder), both in eval mode:

        feats, feat_len = preprocessor(input_signal=wavs, length=wav_len)     # 16 kHz float audio
        hidden, hidden_len = encoder(audio_signal=feats, length=feat_len)     # [B, 176, T]
        hidden = hidden.transpose(1, 2)                                       # [B, T, 176], 40 ms/frame
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    modules = []
    for part in ("preprocessor", "encoder"):
        module = EncDecCTCModelBPE.from_config_dict(OmegaConf.create(state[f"{part}_cfg"]))
        module.load_state_dict(state[part])
        modules.append(module.to(device).eval())
    return tuple(modules)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def greedy_decode(ids: list[int], blank: int, tokenizer) -> str:
    """CTC rule: merge repeats, then drop blanks."""
    out = [t for i, t in enumerate(ids) if t != blank and (i == 0 or t != ids[i - 1])]
    return normalize_text(tokenizer.ids_to_text(out)) if out else ""


@torch.no_grad()
def evaluate(model, items, args, device, amp_dtype, desc):
    model.eval()
    batches = make_batches(items, args.max_batch_seconds, args.max_batch_size)
    hyps = [""] * len(items)
    blank = blank_id(model)
    for batch in tqdm(make_loader(items, batches, args.num_workers), desc=desc, leave=False):
        log_probs, frames = run_model(model, batch, device, amp_dtype)
        for i, seq, n in zip(batch["index"], log_probs.argmax(-1).tolist(), frames.tolist()):
            hyps[i] = greedy_decode(seq[:n], blank, model.tokenizer)      # ignore output on padding

    refs = [it["text"] for it in items]
    metrics = {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "n": len(items)}
    for mic in ("headset", "far"):
        idx = [i for i, it in enumerate(items) if it["mic"] == mic]
        if idx:
            metrics[f"wer_{mic}"] = jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx])
    return metrics, hyps


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def build_optimizer(model, args):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = args.head_lr if name.startswith("decoder.") else args.encoder_lr
        wd = 0.0 if p.ndim < 2 or "pos_bias" in name else args.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return torch.optim.AdamW(
        [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()],
        betas=(0.9, 0.98), eps=1e-8,
    )


def pick_precision(device, choice):
    if device.type != "cuda" or choice == "no":
        return None
    if choice == "auto":
        choice = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[choice]


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--slurp_dir", type=Path, required=True, help="root of the cloned slurp repo")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--model", default="nvidia/stt_en_conformer_ctc_small",
                    help="pretrained NeMo CTC-BPE model name, or a local .nemo file")
    ap.add_argument("--use_synthetic", action="store_true", help="also train on train_synthetic")
    ap.add_argument("--mic", choices=["all", "headset", "far"], default="all", help="training recordings to use")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--encoder_lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-4, help="the CTC head is already trained too")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_batch_seconds", type=float, default=120, help="padded audio per batch; lower if out of memory")
    ap.add_argument("--max_batch_size", type=int, default=48)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--min_seconds", type=float, default=0.5, help="training only")
    ap.add_argument("--max_seconds", type=float, default=20.0, help="training only")
    ap.add_argument("--no_spec_augment", action="store_true", help="turn off the checkpoint's SpecAugment")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "no"], default="auto")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="use only N recordings per split (debugging)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_precision(device, args.precision)
    print(f"device={device} amp={amp_dtype}")

    # ---- data ----
    train = load_split(args.slurp_dir, "train", args.mic, args.limit)
    if args.use_synthetic:
        train += load_split(args.slurp_dir, "train_synthetic", "all", args.limit)
    dev = load_split(args.slurp_dir, "devel", limit=args.limit)
    test = load_split(args.slurp_dir, "test", limit=args.limit)
    add_durations(train + dev + test, args.output_dir / "durations.json")
    n_all = len(train)
    # Length filtering is for training only: dropping dev/test items would distort WER.
    train = [it for it in train if args.min_seconds <= it["duration"] <= args.max_seconds]
    for name, items in (("train", train), ("devel", dev), ("test", test)):
        print(f"{name}: {len(items)} recordings, {sum(it['duration'] for it in items) / 3600:.1f} h")
    print(f"dropped {n_all - len(train)} training recordings by length")

    # ---- model ----
    model = load_model(args.model, device)
    if args.no_spec_augment:
        model.spec_augmentation = None
    blank = blank_id(model)
    for items in (train, dev, test):
        add_token_ids(items, model.tokenizer)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{blank} tokens + blank")

    # ---- optimisation ----
    def epoch_batches(epoch):
        return make_batches(train, args.max_batch_seconds, args.max_batch_size, seed=args.seed + epoch)

    total_steps = sum(math.ceil(len(epoch_batches(e)) / args.grad_accum) for e in range(args.epochs))
    warmup = max(1, int(total_steps * args.warmup_ratio))
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{total_steps} optimizer steps, {warmup} warmup")

    start_epoch, best_wer = 0, float("inf")
    last_ckpt = args.output_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        if state["total_steps"] != total_steps:
            raise SystemExit("--resume needs the same data, batch and epoch arguments as the original run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_wer = state["epoch"] + 1, state["best_wer"]
        print(f"resumed after epoch {state['epoch'] + 1}, best dev WER {best_wer:.4f}")

    if start_epoch == 0:
        metrics, _ = evaluate(model, dev, args, device, amp_dtype, "devel")
        print("before fine-tuning: " + " ".join(f"dev_{k}={v:.4f}" for k, v in metrics.items() if k != "n"))

    # ---- loop ----
    for epoch in range(start_epoch, args.epochs):
        model.train()
        batches = epoch_batches(epoch)
        bar = tqdm(make_loader(train, batches, args.num_workers), desc=f"epoch {epoch + 1}/{args.epochs}")
        total_loss = 0.0
        for step, batch in enumerate(bar, 1):
            log_probs, frames = run_model(model, batch, device, amp_dtype)
            loss = torch.nn.functional.ctc_loss(
                log_probs.transpose(0, 1), batch["ids"].to(device), frames.long(),
                batch["ids_len"].to(device), blank=blank, reduction="mean", zero_infinity=True)
            scaler.scale(loss / args.grad_accum).backward()
            total_loss += loss.item()

            if step % args.grad_accum == 0 or step == len(batches):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                # GradScaler skips bad steps itself in fp16; do the same for bf16 / fp32.
                if scaler.is_enabled() or torch.isfinite(grad_norm):
                    scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(loss=f"{total_loss / step:.3f}")

        metrics, hyps = evaluate(model, dev, args, device, amp_dtype, "devel")
        print(f"epoch {epoch + 1}: train_loss={total_loss / len(batches):.4f} "
              + " ".join(f"dev_{k}={v:.4f}" for k, v in metrics.items() if k != "n"))
        for i in range(min(2, len(dev))):
            print(f"   ref: {dev[i]['text']}\n   hyp: {hyps[i]}")

        if metrics["wer"] < best_wer:
            best_wer = metrics["wer"]
            model.save_to(str(args.output_dir / "best_ctc.nemo"))
            save_encoder(model, args.output_dir / "encoder.pt")          # no CTC head
            print(f"   saved new best (dev WER {best_wer:.4f})")

        tmp = last_ckpt.with_suffix(".tmp")               # atomic: a crash cannot corrupt last.pt
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "best_wer": best_wer, "total_steps": total_steps,
        }, tmp)
        tmp.replace(last_ckpt)

    # ---- final test with the best dev checkpoint ----
    model = load_model(str(args.output_dir / "best_ctc.nemo"), device)
    metrics, hyps = evaluate(model, test, args, device, amp_dtype, "test")
    print("TEST", json.dumps(metrics, indent=2))
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(args.output_dir / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for it, hyp in zip(test, hyps):
            f.write(json.dumps({"file": it["file"], "ref": it["text"], "hyp": hyp}) + "\n")


if __name__ == "__main__":
    main()
