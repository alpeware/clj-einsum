#!/usr/bin/env python3
"""Export hexgrad/Kokoro-82M (kokoro-v1_0.pth + voicepacks) to folded .safetensors
for zero-copy Panama FFM loading in alpeware/clj-einsum, and generate real-weight
PyTorch golden reference tensors for M2b numerical parity tests (< 1e-4).
"""
import argparse
import json
import os
import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def fold_weight_norm_state_dict(raw_ckpt):
    """Flattens Kokoro's nested state dict ({bert, bert_encoder, predictor, text_encoder, decoder})
    and folds every PyTorch weight_norm (weight_g, weight_v) pair into a single `weight` tensor."""
    flat = {}
    for top_k, sub_sd in raw_ckpt.items():
        if isinstance(sub_sd, dict):
            for k, v in sub_sd.items():
                clean_k = k[7:] if k.startswith("module.") else k
                flat[f"{top_k}.{clean_k}"] = v.detach().cpu().float().contiguous()
        elif torch.is_tensor(sub_sd):
            flat[top_k] = sub_sd.detach().cpu().float().contiguous()

    folded = {}
    consumed = set()
    for k, v in flat.items():
        if k.endswith(".weight_g"):
            prefix = k[:-len(".weight_g")]
            vk = prefix + ".weight_v"
            if vk in flat:
                wg = v
                wv = flat[vk]
                # PyTorch weight_norm dim=0 (default): g * v / ||v||_2 over dims 1..N
                dims = tuple(range(1, wv.ndim))
                norm = torch.linalg.vector_norm(wv, dim=dims, keepdim=True).clamp_min(1e-12)
                w = (wg * (wv / norm)).contiguous()
                folded[prefix + ".weight"] = w
                consumed.add(k)
                consumed.add(vk)
                continue
        if k not in consumed and not k.endswith(".weight_v"):
            folded[k] = v
    # Catch any orphan weight_v if present
    for k, v in flat.items():
        if k not in consumed and k.endswith(".weight_v"):
            folded[k] = v
    return folded


def generate_real_weight_golden(folded, voice_tensor, out_path):
    """Runs real Kokoro-82M folded layers in PyTorch on a deterministic phoneme sequence
    and saves inputs + exact outputs to `out_path` for clj-einsum M2b parity verification."""
    torch.manual_seed(20261121)
    # Real phoneme IDs for "Hello from Bitecho Hive" (from Kokoro 178-vocab, padded with 0 start/end)
    phoneme_ids = torch.tensor([[0, 50, 83, 54, 156, 16, 48, 60, 135, 55, 16, 44, 43, 62, 83, 53, 156, 0]], dtype=torch.long)
    T = phoneme_ids.shape[1]
    style_256 = voice_tensor[T - 1, 0].float().contiguous()  # [256]

    # 1. TextEncoder Embedding + Conv1d block 0 (k=5, pad=2) + BiLSTM (real 512-dim weights!)
    emb_w = folded["text_encoder.embedding.weight"]  # [178, 512]
    x_emb = F.embedding(phoneme_ids, emb_w).transpose(1, 2).contiguous()  # [1, 512, T]

    conv0_w = folded["text_encoder.cnn.0.0.weight"]  # [512, 512, 5]
    conv0_b = folded["text_encoder.cnn.0.0.bias"]    # [512]
    x_conv0 = F.conv1d(x_emb, conv0_w, conv0_b, stride=1, padding=2).contiguous()  # [1, 512, T]

    # 2. Real Decoder Generator Upsample 0 (ConvTranspose1d, stride=10, k=20, pad=5) on small T=4
    up0_w = folded["decoder.generator.ups.0.weight"]  # [512, 256, 20]
    up0_b = folded["decoder.generator.ups.0.bias"]    # [256]
    gen_in = torch.randn(1, 512, 4, dtype=torch.float32) * 0.1
    gen_up0 = F.conv_transpose1d(gen_in, up0_w, up0_b, stride=10, padding=5).contiguous()

    # 3. Real TextEncoder BiLSTM on real weights (subset T=6 for fast exact parity test)
    lstm_x = (torch.randn(6, 512, dtype=torch.float32) * 0.1).contiguous()
    lstm = torch.nn.LSTM(512, 256, batch_first=True, bidirectional=True)
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(folded["text_encoder.lstm.weight_ih_l0"])
        lstm.weight_hh_l0.copy_(folded["text_encoder.lstm.weight_hh_l0"])
        lstm.bias_ih_l0.copy_(folded["text_encoder.lstm.bias_ih_l0"])
        lstm.bias_hh_l0.copy_(folded["text_encoder.lstm.bias_hh_l0"])
        lstm.weight_ih_l0_reverse.copy_(folded["text_encoder.lstm.weight_ih_l0_reverse"])
        lstm.weight_hh_l0_reverse.copy_(folded["text_encoder.lstm.weight_hh_l0_reverse"])
        lstm.bias_ih_l0_reverse.copy_(folded["text_encoder.lstm.bias_ih_l0_reverse"])
        lstm.bias_hh_l0_reverse.copy_(folded["text_encoder.lstm.bias_hh_l0_reverse"])
        lstm_out, _ = lstm(lstm_x.unsqueeze(0))
    lstm_out = lstm_out.squeeze(0).contiguous()  # [6, 512]

    golden = {
        "style_256": style_256,
        "text_enc_emb_in": x_emb,
        "text_enc_conv0_out": x_conv0,
        "gen_up0_in": gen_in,
        "gen_up0_out": gen_up0,
        "lstm_in": lstm_x,
        "lstm_out": lstm_out,
    }
    save_file(golden, out_path)
    return {k: list(v.shape) for k, v in golden.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/tmp/kokoro-82m-weights")
    args = ap.parse_args()

    pth_path = os.path.join(args.weights_dir, "kokoro-v1_0.pth")
    voice_path = os.path.join(args.weights_dir, "af_heart.pt")
    raw = torch.load(pth_path, map_location="cpu", weights_only=True)
    folded = fold_weight_norm_state_dict(raw)

    folded_path = os.path.join(args.weights_dir, "kokoro-v1_0-folded.safetensors")
    save_file(folded, folded_path)

    voice = torch.load(voice_path, map_location="cpu", weights_only=True).float().contiguous()
    voice_out = os.path.join(args.weights_dir, "af_heart.safetensors")
    save_file({"voice": voice}, voice_out)

    golden_path = os.path.join(args.weights_dir, "kokoro-real-weights-golden.safetensors")
    golden_shapes = generate_real_weight_golden(folded, voice, golden_path)

    total_params = sum(t.numel() for t in folded.values())
    print(json.dumps({
        "folded_safetensors": folded_path,
        "tensor_count": len(folded),
        "total_params": total_params,
        "voice_shape": list(voice.shape),
        "golden_path": golden_path,
        "golden_shapes": golden_shapes,
    }, indent=2))


if __name__ == "__main__":
    main()
