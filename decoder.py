"""
decoder.py
Autoregressive Transformer decoder that *generates* the semantic frame.

Replaces (or complements) the BiLSTM + CTC slot tagger. Instead of labelling
every encoder frame independently, the decoder cross-attends over the whole
encoder output and writes the tagged transcript token by token, conditioning
each token on everything it has generated so far. This is the decoder style
used by seq2seq SLU models such as NVIDIA's Conformer-Transformer SLURP model.

Target sequence
---------------
The decoder reuses the SAME tokenisation as the CTC branch (char or BPE from
vocab.py / vocab_bpe.py), so metrics.slu_f1 and the slot extraction code work
unchanged on its output.

    decoder_predicts_intent = False:
        <sos> t_1 t_2 ... t_N <eos>
    decoder_predicts_intent = True  (full frame, NVIDIA-style):
        <sos> <intent_k> t_1 t_2 ... t_N <eos>

Output id layout (V = size of the CTC vocab):
    0 .. V-1          text / slot-tag tokens (blank and pad are never generated)
    V                 <sos>
    V+1               <eos>
    V+2 .. V+2+I-1    one token per intent (only if decoder_predicts_intent)
"""
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for decoder token embeddings."""

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class FrameDecoder(nn.Module):
    def __init__(
        self,
        enc_dim: int,
        text_vocab_size: int,
        num_intents: int,
        blank_id: int,
        pad_id: int,
        predict_intent: bool = False,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        label_smoothing: float = 0.1,
        max_len: int = 1024,
    ):
        super().__init__()
        self.V = text_vocab_size
        self.sos_id = self.V
        self.eos_id = self.V + 1
        self.intent_offset = self.V + 2
        self.predict_intent = predict_intent
        self.num_intents = num_intents
        self.out_size = self.V + 2 + (num_intents if predict_intent else 0)
        self.d_model = d_model
        self.label_smoothing = label_smoothing

        # Project SSL encoder features (768/1024-d) down to the decoder width.
        self.mem_proj = nn.Sequential(
            nn.Linear(enc_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)
        )
        self.embed = nn.Embedding(self.out_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers,
                                             norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, self.out_size)

        # Which output ids are legal at a "text" step vs. the "intent" step.
        text_ok = torch.zeros(self.out_size, dtype=torch.bool)
        text_ok[: self.V] = True
        text_ok[blank_id] = False
        text_ok[pad_id] = False
        text_ok[self.eos_id] = True
        intent_ok = torch.zeros(self.out_size, dtype=torch.bool)
        if predict_intent:
            intent_ok[self.intent_offset:] = True
        self.register_buffer("text_ok", text_ok, persistent=False)
        self.register_buffer("intent_ok", intent_ok, persistent=False)

    # ------------------------------------------------------------------ #
    # Teacher-forcing targets
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_padded(ctc_targets, target_lens):
        """Accept either padded (B, S) targets or the flat 1-D concatenated
        format that F.ctc_loss also allows, and return padded (B, S)."""
        if ctc_targets.dim() == 2:
            return ctc_targets
        chunks = torch.split(ctc_targets, target_lens.tolist())
        return nn.utils.rnn.pad_sequence(list(chunks), batch_first=True, padding_value=0)

    def build_targets(self, ctc_targets, target_lens, intent_ids=None):
        """Returns (dec_in, dec_out, dec_pad_mask).

        dec_in  : (B, S+1) <sos> + sequence, shifted right
        dec_out : (B, S+1) sequence + <eos>, -100 where padded (ignored by CE)
        dec_pad_mask : (B, S+1) True where dec_in is padding
        Lengths come from target_lens, so the value used to pad ctc_targets
        never leaks into the decoder.
        """
        device = target_lens.device
        tok = self._to_padded(ctc_targets, target_lens).to(device)
        B = tok.size(0)
        L = target_lens.long()
        max_L = int(L.max().item()) if B > 0 else 0
        tok = tok[:, :max_L]
        valid = torch.arange(max_L, device=device)[None, :] < L[:, None]

        if self.predict_intent:
            assert intent_ids is not None, "intent_ids required when decoder predicts intent"
            intent_tok = (intent_ids.long() + self.intent_offset).unsqueeze(1)
            tok = torch.cat([intent_tok, tok], dim=1)
            valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), valid], dim=1)
            L = L + 1
            max_L += 1

        S = max_L + 1  # room for <sos>/<eos>
        dec_out = torch.full((B, S), -100, dtype=torch.long, device=device)
        dec_out[:, :max_L][valid] = tok[valid]
        dec_out[torch.arange(B, device=device), L] = self.eos_id

        dec_in = torch.full((B, S), self.eos_id, dtype=torch.long, device=device)
        dec_in[:, 0] = self.sos_id
        dec_in[:, 1:][valid] = tok[valid]

        dec_pad_mask = torch.arange(S, device=device)[None, :] > L[:, None]
        return dec_in, dec_out, dec_pad_mask

    # ------------------------------------------------------------------ #
    # Forward / loss
    # ------------------------------------------------------------------ #
    @staticmethod
    def _causal_mask(T, device):
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

    def _decode_step_all(self, mem, mem_pad_mask, dec_in, dec_pad_mask=None):
        x = self.pos(self.embed(dec_in) * math.sqrt(self.d_model))
        h = self.decoder(
            x, mem,
            tgt_mask=self._causal_mask(dec_in.size(1), dec_in.device),
            tgt_key_padding_mask=dec_pad_mask,
            memory_key_padding_mask=mem_pad_mask,
        )
        return self.out(h)

    def forward(self, enc_feats, frame_mask, dec_in, dec_pad_mask):
        """enc_feats: (B, T, H); frame_mask: (B, T) 1 = valid frame."""
        mem = self.mem_proj(enc_feats)
        return self._decode_step_all(mem, frame_mask == 0, dec_in, dec_pad_mask)

    def loss(self, logits, dec_out):
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), dec_out.reshape(-1),
            ignore_index=-100, label_smoothing=self.label_smoothing,
        )

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def greedy_decode(self, enc_feats, frame_mask, max_len: int = 300):
        """Batched greedy decoding.

        Returns a list of (intent_id or None, [text token ids]) per utterance.
        Step 0 is restricted to intent tokens when predict_intent=True; every
        other step is restricted to text tokens + <eos>.
        """
        mem = self.mem_proj(enc_feats)
        mem_pad = frame_mask == 0
        B = mem.size(0)
        ys = torch.full((B, 1), self.sos_id, dtype=torch.long, device=mem.device)
        finished = torch.zeros(B, dtype=torch.bool, device=mem.device)
        steps = max_len + (1 if self.predict_intent else 0)

        for step in range(steps):
            logits = self._decode_step_all(mem, mem_pad, ys)[:, -1]  # (B, out)
            allowed = self.intent_ok if (self.predict_intent and step == 0) else self.text_ok
            logits = logits.masked_fill(~allowed, float("-inf"))
            nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.eos_id), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == self.eos_id
            if bool(finished.all()):
                break

        results = []
        for row in ys[:, 1:].tolist():
            intent = None
            if self.predict_intent:
                intent = row[0] - self.intent_offset
                row = row[1:]
            toks = []
            for t in row:
                if t == self.eos_id:
                    break
                toks.append(t)
            results.append((intent, toks))
        return results


def tokens_to_text(vocab, ids):
    """Turn decoder token ids into a tagged string with the existing CTC vocab.

    vocab.decode() performs CTC collapsing (drops blanks, merges repeats), which
    would wrongly turn "hello" into "helo" for a plain token sequence. Putting a
    blank after every token stops repeats from merging, so decode() returns the
    sequence unchanged.
    """
    spaced = []
    for t in ids:
        spaced.extend([t, vocab.blank_id])
    return vocab.decode(spaced)
