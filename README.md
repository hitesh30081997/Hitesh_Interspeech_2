# Hitesh_icassp_6
## Decoder options

`--decoder_type` selects how slots (and optionally the intent) are produced:

| value | what it does |
|---|---|
| `ctc` (default) | original RoBiSLU: BiLSTM + CTC tagger |
| `transformer` | autoregressive Transformer decoder (`decoder.py`) cross-attends over the SSL encoder and generates the tagged transcript |
| `hybrid` | both on a shared encoder, joint CTC/attention loss; attention output used for prediction, CTC F1 also reported |

Add `--decoder_predicts_intent` to make the decoder generate the full frame (`<intent> tagged transcript <eos>`). The pooled intent head is still trained and reported as `intent_accuracy_head`.

The decoder starts from random weights, so give it a higher learning rate than the encoder with `--head_lr` (e.g. `5e-4`). Use the same `--head_lr` for the CTC runs when comparing.

```bash
# SSL encoder + Transformer decoder generating the frame
python train.py --slurp_jsonl_dir ... --audio_root ... --output_dir ckpt_wavlm_tf \
  --hubert_name microsoft/wavlm-base-plus --layer_fusion weighted_sum \
  --decoder_type transformer --decoder_predicts_intent --head_lr 5e-4 --vocab_type bpe

# Joint CTC/attention
python train.py ... --decoder_type hybrid --decoder_predicts_intent \
  --ctc_loss_weight 0.3 --att_loss_weight 0.7 --head_lr 5e-4
```

`train.py` writes `model_config.json` into the output dir, and `infer.py` reads it, so inference needs only `--ckpt --ckpt_dir --wav`.
