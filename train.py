"""
train.py
End-to-end training for the HuBERT SLURP SLU model.

Usage:
    python train.py \
        --slurp_jsonl_dir /path/to/slurp/dataset/slurp \
        --audio_root /path/to/slurp/audio \
        --output_dir ./ckpt \
        --hubert_name facebook/hubert-base-ls960 \
        --semantic_layer 8 \
        --epochs 20 --batch_size 8 --lr 3e-5

Transformer decoder that generates the frame (intent + tagged transcript):
    python train.py ... --decoder_type transformer --decoder_predicts_intent \
        --head_lr 5e-4

Joint CTC/attention (hybrid):
    python train.py ... --decoder_type hybrid --ctc_loss_weight 0.3 \
        --att_loss_weight 0.7 --head_lr 5e-4
"""
import argparse
import functools
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from vocab import CTCVocab, build_label_maps, extract_slots_from_tagged_text
from dataset import SlurpDataset, collate_fn
from model import HubertSLUModel
from decoder import tokens_to_text
from metrics import intent_accuracy, slu_f1

# Args that define the architecture; saved to model_config.json so infer.py
# can rebuild exactly the same model.
MODEL_CONFIG_KEYS = [
    "hubert_name", "semantic_layer", "vocab_type", "layer_fusion", "fusion_layers",
    "decoder_type", "decoder_predicts_intent", "dec_d_model", "dec_heads",
    "dec_layers", "dec_ff", "dec_dropout", "label_smoothing", "max_decode_len",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--slurp_jsonl_dir", required=True,
                    help="Directory containing train.jsonl / devel.jsonl / test.jsonl")
    p.add_argument("--audio_root", required=True,
                    help="Directory containing slurp_real/ and slurp_synth/")
    p.add_argument("--output_dir", default="./ckpt")
    p.add_argument("--hubert_name", default="facebook/hubert-base-ls960")
    p.add_argument("--semantic_layer", type=int, default=8,
                    help="Index into HuBERT hidden_states to read out (1..num_layers)")
    p.add_argument("--vocab_type", choices=["char", "bpe"], default="char",
                    help="CTC target granularity: char-level (vocab.CTCVocab) or "
                         "subword BPE (vocab_bpe.BPECTCVocab, trained from train.jsonl)")
    p.add_argument("--bpe_vocab_size", type=int, default=500,
                    help="Target BPE vocab size, only used when --vocab_type bpe")
    p.add_argument("--layer_fusion", choices=["single", "weighted_sum"], default="single",
                    help="'single': use hidden_states[semantic_layer] only. "
                         "'weighted_sum': learned SUPERB-style softmax-weighted sum "
                         "over --fusion_layers, with separate weights for the intent "
                         "and slot branches.")
    p.add_argument("--fusion_layers", type=str, default=None,
                    help="Comma-separated hidden_states indices to fuse over, e.g. "
                         "'4,6,8,10,12'. Only used when --layer_fusion weighted_sum. "
                         "Default: every Transformer block output (1..num_hidden_layers).")
    p.add_argument("--freeze_feature_extractor", action="store_true", default=True)
    p.add_argument("--freeze_encoder_layers", type=int, default=0,
                    help="Freeze the first N Transformer blocks (<= semantic_layer makes sense)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--ctc_loss_weight", type=float, default=1.0)
    # ---- Decoder ----
    p.add_argument("--decoder_type", choices=["ctc", "transformer", "hybrid"], default="ctc",
                    help="'ctc': original BiLSTM+CTC tagger. 'transformer': autoregressive "
                         "decoder that generates the tagged transcript. 'hybrid': both, "
                         "trained jointly; the attention output is used for prediction.")
    p.add_argument("--decoder_predicts_intent", action="store_true",
                    help="Transformer decoder generates the intent as its first token "
                         "(full semantic frame). The pooled intent head is still trained "
                         "and reported as intent_accuracy_head.")
    p.add_argument("--att_loss_weight", type=float, default=1.0)
    p.add_argument("--dec_d_model", type=int, default=256)
    p.add_argument("--dec_heads", type=int, default=4)
    p.add_argument("--dec_layers", type=int, default=4)
    p.add_argument("--dec_ff", type=int, default=1024)
    p.add_argument("--dec_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--max_decode_len", type=int, default=300,
                    help="Max generated tokens (char-level SLURP needs ~250; BPE far fewer)")
    p.add_argument("--head_lr", type=float, default=None,
                    help="LR for everything except the speech encoder (heads, BiLSTM, "
                         "Transformer decoder). Default: same as --lr (original behaviour). "
                         "A decoder trained from scratch needs much more than 3e-5; try 5e-4.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_audio_seconds", type=float, default=15.0)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_or_load_vocabs(args, out_dir):
    intent_map_path = out_dir / "intent_labels.json"
    train_jsonl = Path(args.slurp_jsonl_dir) / "train.jsonl"

    if args.vocab_type == "bpe":
        from vocab_bpe import BPECTCVocab, build_bpe_vocab_from_jsonl
        ctc_vocab_path = out_dir / "bpe_tokenizer.json"
        if intent_map_path.exists() and ctc_vocab_path.exists():
            intent_list = json.loads(intent_map_path.read_text())
            ctc_vocab = BPECTCVocab.load(ctc_vocab_path)
        else:
            intent_list, _ = build_label_maps([train_jsonl])
            out_dir.mkdir(parents=True, exist_ok=True)
            intent_map_path.write_text(json.dumps(intent_list, indent=2))
            ctc_vocab = build_bpe_vocab_from_jsonl(
                [train_jsonl], vocab_size=args.bpe_vocab_size, save_path=ctc_vocab_path
            )
    else:
        ctc_vocab_path = out_dir / "ctc_vocab.json"
        if intent_map_path.exists() and ctc_vocab_path.exists():
            intent_list = json.loads(intent_map_path.read_text())
            ctc_vocab = CTCVocab.load(ctc_vocab_path)
        else:
            intent_list, slot_types = build_label_maps([train_jsonl])
            ctc_vocab = CTCVocab(slot_types)
            out_dir.mkdir(parents=True, exist_ok=True)
            intent_map_path.write_text(json.dumps(intent_list, indent=2))
            ctc_vocab.save(ctc_vocab_path)

    intent2id = {label: i for i, label in enumerate(intent_list)}
    return intent_list, intent2id, ctc_vocab


@torch.no_grad()
def evaluate(model, loader, device, ctc_vocab, intent_list, max_decode_len=300):
    """Primary metrics ('intent_accuracy', 'f1', ...) come from the Transformer
    decoder when one is used, otherwise from the CTC branch. Extra keys:
      intent_accuracy_head : pooled intent head (always present)
      ctc_f1 / ctc_precision / ctc_recall : CTC branch, in hybrid mode
    """
    model.eval()
    head_intents, dec_intents, gold_intents = [], [], []
    ctc_texts, att_texts, gold_texts = [], [], []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        outputs = model(batch["input_values"], batch["attention_mask"])

        head_intents.extend(outputs["intent_logits"].argmax(-1).tolist())
        gold_intents.extend(batch["intent_ids"].tolist())
        gold_texts.extend(batch["tagged_texts"])

        if model.use_ctc:
            greedy_ids = outputs["ctc_log_probs"].argmax(-1).transpose(0, 1).tolist()  # (B, T)
            feat_lens = outputs["feat_lens"].tolist()
            for ids, L in zip(greedy_ids, feat_lens):
                ctc_texts.append(ctc_vocab.decode(ids[:L]))

        if model.use_att:
            for intent_id, toks in model.att_decode(outputs, max_len=max_decode_len):
                att_texts.append(tokens_to_text(ctc_vocab, toks))
                dec_intents.append(intent_id)

    metrics = {"intent_accuracy_head": intent_accuracy(head_intents, gold_intents)}
    if model.decoder_predicts_intent:
        metrics["intent_accuracy"] = intent_accuracy(dec_intents, gold_intents)
    else:
        metrics["intent_accuracy"] = metrics["intent_accuracy_head"]

    if model.use_att:
        metrics.update(slu_f1(att_texts, gold_texts))
        if model.use_ctc:
            metrics.update({f"ctc_{k}": v for k, v in slu_f1(ctc_texts, gold_texts).items()})
    else:
        metrics.update(slu_f1(ctc_texts, gold_texts))
    model.train()
    return metrics


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intent_list, intent2id, ctc_vocab = build_or_load_vocabs(args, out_dir)
    print(f"[vocab] {len(intent_list)} intents, {len(ctc_vocab)} CTC symbols")

    train_ds = SlurpDataset(
        Path(args.slurp_jsonl_dir) / "train.jsonl", args.audio_root,
        ctc_vocab, intent2id, args.max_audio_seconds,
    )
    dev_ds = SlurpDataset(
        Path(args.slurp_jsonl_dir) / "devel.jsonl", args.audio_root,
        ctc_vocab, intent2id, args.max_audio_seconds,
    )
    print(f"[data] train={len(train_ds)} dev={len(dev_ds)}")

    collate = functools.partial(collate_fn, pad_id=ctc_vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate)

    model = HubertSLUModel(
        num_intents=len(intent_list),
        ctc_vocab_size=len(ctc_vocab),
        pad_id=ctc_vocab.pad_id,
        blank_id=ctc_vocab.blank_id,
        hubert_name=args.hubert_name,
        semantic_layer=args.semantic_layer,
        layer_fusion=args.layer_fusion,
        fusion_layers=([int(x) for x in args.fusion_layers.split(",")]
                       if args.fusion_layers else None),
        freeze_feature_extractor=args.freeze_feature_extractor,
        freeze_encoder_layers=args.freeze_encoder_layers,
        decoder_type=args.decoder_type,
        decoder_predicts_intent=args.decoder_predicts_intent,
        dec_d_model=args.dec_d_model,
        dec_heads=args.dec_heads,
        dec_layers=args.dec_layers,
        dec_ff=args.dec_ff,
        dec_dropout=args.dec_dropout,
        label_smoothing=args.label_smoothing,
    )
    model.to(args.device)
    n_enc = sum(p.numel() for p in model.encoder_parameters())
    n_head = sum(p.numel() for p in model.head_parameters())
    print(f"[model] decoder={args.decoder_type} trainable encoder={n_enc/1e6:.1f}M "
          f"heads/decoder={n_head/1e6:.1f}M")

    (out_dir / "model_config.json").write_text(
        json.dumps({k: getattr(args, k) for k in MODEL_CONFIG_KEYS}, indent=2)
    )

    head_lr = args.head_lr if args.head_lr is not None else args.lr
    optimizer = torch.optim.AdamW([
        {"params": model.encoder_parameters(), "lr": args.lr},
        {"params": model.head_parameters(), "lr": head_lr},
    ])
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, head_lr], total_steps=max(1, total_steps)
    )

    best_f1 = -1.0
    step = 0
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for batch in pbar:
            batch = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            outputs = model(
                batch["input_values"], batch["attention_mask"],
                ctc_target_lens=batch["ctc_target_lens"],
                ctc_targets=batch["ctc_targets"],
                intent_ids=batch["intent_ids"],
            )
            loss, parts = model.compute_loss(
                batch, outputs,
                ctc_loss_weight=args.ctc_loss_weight,
                att_loss_weight=args.att_loss_weight,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            step += 1
            if step % args.log_every == 0:
                pbar.set_postfix(loss=float(loss), **{k: float(v) for k, v in parts.items()})

        metrics = evaluate(model, dev_loader, args.device, ctc_vocab, intent_list,
                           max_decode_len=args.max_decode_len)
        print(f"[epoch {epoch}] dev intent_acc={metrics['intent_accuracy']:.4f} "
              f"(head={metrics['intent_accuracy_head']:.4f}) "
              f"slu_f1={metrics['f1']:.4f} (P={metrics['precision']:.4f} R={metrics['recall']:.4f})")
        if "ctc_f1" in metrics:
            print(f"[epoch {epoch}] dev ctc-branch slu_f1={metrics['ctc_f1']:.4f}")

        fusion_weights = model.log_layer_fusion_weights()
        if fusion_weights is not None:
            print(f"[epoch {epoch}] layer fusion weights (layers={fusion_weights['layers']})")
            print(f"    intent: {[round(w, 3) for w in fusion_weights['intent']]}")
            print(f"    slot  : {[round(w, 3) for w in fusion_weights['slot']]}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"[epoch {epoch}] new best model saved (slu_f1={best_f1:.4f})")

    torch.save(model.state_dict(), out_dir / "last_model.pt")


if __name__ == "__main__":
    main()
