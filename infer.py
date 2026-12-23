"""
infer.py
Run inference on a single audio file with a trained checkpoint.

Usage:
    python infer.py --ckpt ckpt/best_model.pt --ckpt_dir ckpt \
        --wav path/to/utterance.wav

If ckpt_dir contains model_config.json (written by train.py), the architecture
(encoder, layer fusion, decoder type, decoder size...) is read from it and the
matching command-line flags are ignored. Older checkpoints without that file
fall back to the flags below (decoder_type defaults to the original "ctc").
"""
import argparse
import json
from pathlib import Path

import torch
import torchaudio

from vocab import CTCVocab, extract_slots_from_tagged_text, strip_tags
from model import HubertSLUModel
from decoder import tokens_to_text
from dataset import TARGET_SR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ckpt_dir", required=True,
                   help="Dir with intent_labels.json / ctc_vocab.json (and model_config.json)")
    p.add_argument("--wav", required=True)
    p.add_argument("--hubert_name", default="facebook/hubert-base-ls960")
    p.add_argument("--semantic_layer", type=int, default=8)
    p.add_argument("--vocab_type", choices=["char", "bpe"], default="char")
    p.add_argument("--layer_fusion", choices=["single", "weighted_sum"], default="single",
                    help="Must match what the checkpoint was trained with.")
    p.add_argument("--fusion_layers", type=str, default=None,
                    help="Comma-separated hidden_states indices; must match training.")
    p.add_argument("--decoder_type", choices=["ctc", "transformer", "hybrid"], default="ctc")
    p.add_argument("--decoder_predicts_intent", action="store_true")
    p.add_argument("--dec_d_model", type=int, default=256)
    p.add_argument("--dec_heads", type=int, default=4)
    p.add_argument("--dec_layers", type=int, default=4)
    p.add_argument("--dec_ff", type=int, default=1024)
    p.add_argument("--dec_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--max_decode_len", type=int, default=300)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg_path = Path(args.ckpt_dir) / "model_config.json"
    if cfg_path.exists():
        for k, v in json.loads(cfg_path.read_text()).items():
            setattr(args, k, v)
    return args


def load_audio(path):
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
    return waveform  # (1, T)


def main():
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    intent_list = json.loads((ckpt_dir / "intent_labels.json").read_text())
    if args.vocab_type == "bpe":
        from vocab_bpe import BPECTCVocab
        ctc_vocab = BPECTCVocab.load(ckpt_dir / "bpe_tokenizer.json")
    else:
        ctc_vocab = CTCVocab.load(ckpt_dir / "ctc_vocab.json")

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
        decoder_type=args.decoder_type,
        decoder_predicts_intent=args.decoder_predicts_intent,
        dec_d_model=args.dec_d_model,
        dec_heads=args.dec_heads,
        dec_layers=args.dec_layers,
        dec_ff=args.dec_ff,
        dec_dropout=args.dec_dropout,
        label_smoothing=args.label_smoothing,
    )
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(args.device).eval()

    waveform = load_audio(args.wav).to(args.device)
    attention_mask = torch.ones(waveform.shape, dtype=torch.long, device=args.device)

    with torch.no_grad():
        outputs = model(waveform, attention_mask)

    intent_id = outputs["intent_logits"].argmax(-1).item()

    if model.use_att:
        dec_intent, toks = model.att_decode(outputs, max_len=args.max_decode_len)[0]
        if dec_intent is not None:
            intent_id = dec_intent
        tagged_text = tokens_to_text(ctc_vocab, toks)
    else:
        greedy_ids = outputs["ctc_log_probs"].argmax(-1).transpose(0, 1)[0]
        L = int(outputs["feat_lens"][0].item())
        tagged_text = ctc_vocab.decode(greedy_ids[:L].tolist())

    intent = intent_list[intent_id]
    transcript = strip_tags(tagged_text)
    slots = extract_slots_from_tagged_text(tagged_text)

    print("Decoder  :", args.decoder_type)
    print("Intent   :", intent)
    print("Transcript:", transcript)
    print("Slots    :", slots)


if __name__ == "__main__":
    main()
