#!/usr/bin/env python3
"""Generate deterministic end-to-end PyTorch KModel golden reference tensors for
Kokoro-82M M4c numerical parity verification in alpeware/clj-einsum.

Runs real hexgrad/Kokoro-82M weights on "Hello from Bitecho Hive."
(phonemes: "həlˈO fɹˈʌm bˈItɛkO hˈIv.") with `af_heart` voice embedding and
deterministic zero-noise SineGen so every stage (ALBERT -> ProsodyPredictor ->
TextEncoder -> Decoder -> iSTFTNet Generator -> 24 kHz PCM) can be verified
layer-by-layer in Clojure `:uop-cpu`.
"""
import argparse
import json
import os
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from kokoro.model import KModel


def make_deterministic_sinegen(sinegen):
    """Monkey-patches SineGen to use zero initial phase and zero additive noise
    so PyTorch and clj-einsum produce exact deterministic harmonic excitation."""
    orig_f02sine = sinegen._f02sine

    def det_f02sine(f0_values):
        rad_values = (f0_values / sinegen.sampling_rate) % 1
        # Zero initial phase (deterministic parity mode)
        rad_values = F.interpolate(
            rad_values.transpose(1, 2),
            scale_factor=1 / sinegen.upsample_scale,
            mode="linear",
        ).transpose(1, 2)
        phase = torch.cumsum(rad_values, dim=1) * 2 * torch.pi
        phase = F.interpolate(
            phase.transpose(1, 2) * sinegen.upsample_scale,
            scale_factor=sinegen.upsample_scale,
            mode="linear",
        ).transpose(1, 2)
        return torch.sin(phase)

    def det_forward(f0):
        fn = torch.multiply(
            f0,
            torch.FloatTensor([[range(1, sinegen.harmonic_num + 2)]]).to(f0.device),
        )
        sine_waves = det_f02sine(fn) * sinegen.sine_amp
        uv = sinegen._f02uv(f0)
        noise = torch.zeros_like(sine_waves)
        sine_waves = sine_waves * uv
        return sine_waves, uv, noise

    sinegen._f02sine = det_f02sine
    sinegen.forward = det_forward
    return orig_f02sine


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/tmp/kokoro-82m-weights")
    ap.add_argument("--phonemes", default="həlˈO fɹˈʌm bˈItɛkO hˈIv.")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    cfg_path = os.path.join(args.weights_dir, "config.json")
    pth_path = os.path.join(args.weights_dir, "kokoro-v1_0.pth")
    voice_path = os.path.join(args.weights_dir, "af_heart.pt")

    m = KModel(config=cfg_path, model=pth_path, disable_complex=False)
    m.eval()
    make_deterministic_sinegen(m.decoder.generator.m_source.l_sin_gen)

    voice = torch.load(voice_path, map_location="cpu", weights_only=True).float()
    ids = [m.vocab[p] for p in args.phonemes if p in m.vocab]
    input_ids = torch.LongTensor([[0, *ids, 0]])
    # Kokoro KPipeline indexes voice[len(phonemes) - 1]
    ref_s = voice[len(ids) - 1].contiguous()  # [1, 256]

    input_lengths = torch.full((1,), input_ids.shape[-1], dtype=torch.long)
    text_mask = torch.zeros((1, input_ids.shape[-1]), dtype=torch.bool)

    # 1. CustomALBERT + bert_encoder
    bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = m.bert_encoder(bert_dur).transpose(-1, -2)

    # 2. ProsodyPredictor: DurationEncoder + lstm + duration_proj
    s_prosody = ref_s[:, 128:]
    d = m.predictor.text_encoder(d_en, s_prosody, input_lengths, text_mask)
    x_dur, _ = m.predictor.lstm(d)
    duration_logits = m.predictor.duration_proj(x_dur)
    duration = torch.sigmoid(duration_logits).sum(axis=-1) / args.speed
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze()

    indices = torch.repeat_interleave(torch.arange(input_ids.shape[1]), pred_dur)
    pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]))
    pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
    pred_aln_trg = pred_aln_trg.unsqueeze(0)

    en = d.transpose(-1, -2) @ pred_aln_trg
    F0_pred, N_pred = m.predictor.F0Ntrain(en, s_prosody)

    # 3. TextEncoder + alignment
    t_en = m.text_encoder(input_ids, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg

    # 4. Decoder + Generator (step by step)
    s_dec = ref_s[:, :128]
    F0_c = m.decoder.F0_conv(F0_pred.unsqueeze(1))
    N_c = m.decoder.N_conv(N_pred.unsqueeze(1))
    x_dec = torch.cat([asr, F0_c, N_c], dim=1)
    dec_encode = m.decoder.encode(x_dec, s_dec)
    asr_res = m.decoder.asr_res(asr)
    x_d = dec_encode
    res = True
    for block in m.decoder.decode:
        if res:
            x_d = torch.cat([x_d, asr_res, F0_c, N_c], dim=1)
        x_d = block(x_d, s_dec)
        if block.upsample_type != "none":
            res = False
    dec_decode = x_d

    gen = m.decoder.generator
    f0_up = gen.f0_upsamp(F0_pred[:, None]).transpose(1, 2)
    har_source, _, _ = gen.m_source(f0_up)
    har_source = har_source.transpose(1, 2).squeeze(1)
    har_spec, har_phase = gen.stft.transform(har_source)
    har = torch.cat([har_spec, har_phase], dim=1)

    xg = dec_decode
    for i in range(gen.num_upsamples):
        xg = F.leaky_relu(xg, negative_slope=0.1)
        x_source = gen.noise_convs[i](har)
        x_source = gen.noise_res[i](x_source, s_dec)
        xg = gen.ups[i](xg)
        if i == gen.num_upsamples - 1:
            xg = gen.reflection_pad(xg)
        xg = xg + x_source
        xs = None
        for j in range(gen.num_kernels):
            rb = gen.resblocks[i * gen.num_kernels + j](xg, s_dec)
            xs = rb if xs is None else xs + rb
        xg = xs / gen.num_kernels
    xg = F.leaky_relu(xg)
    xg = gen.conv_post(xg)
    gen_spec = torch.exp(xg[:, : gen.post_n_fft // 2 + 1, :])
    gen_phase = torch.sin(xg[:, gen.post_n_fft // 2 + 1 :, :])
    audio = gen.stft.inverse(gen_spec, gen_phase).squeeze()

    out_path = os.path.join(args.weights_dir, "kokoro-m4-e2e-golden.safetensors")
    tensors = {
        "input_ids": input_ids.float().contiguous(),
        "style_256": ref_s.squeeze(0).float().contiguous(),
        "bert_dur": bert_dur.float().contiguous(),
        "d_en": d_en.float().contiguous(),
        "d": d.float().contiguous(),
        "duration_logits": duration_logits.float().contiguous(),
        "pred_dur": pred_dur.float().contiguous(),
        "en": en.float().contiguous(),
        "F0_pred": F0_pred.float().contiguous(),
        "N_pred": N_pred.float().contiguous(),
        "t_en": t_en.float().contiguous(),
        "asr": asr.float().contiguous(),
        "dec_encode": dec_encode.float().contiguous(),
        "dec_decode": dec_decode.float().contiguous(),
        "har_source": har_source.float().contiguous(),
        "har": har.float().contiguous(),
        "gen_spec": gen_spec.float().contiguous(),
        "gen_phase": gen_phase.float().contiguous(),
        "audio": audio.float().contiguous(),
    }
    save_file(tensors, out_path)

    rms = float(torch.sqrt(torch.mean(audio ** 2)))
    peak = float(torch.max(torch.abs(audio)))
    print(json.dumps({
        "golden_path": out_path,
        "phonemes": args.phonemes,
        "input_ids": input_ids[0].tolist(),
        "pred_dur": pred_dur.tolist(),
        "total_frames": int(pred_dur.sum().item()),
        "audio_samples": int(audio.numel()),
        "duration_sec": round(audio.numel() / 24000.0, 4),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "shapes": {k: list(v.shape) for k, v in tensors.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
