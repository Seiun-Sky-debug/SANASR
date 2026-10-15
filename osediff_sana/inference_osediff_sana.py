"""
Inference for the OSEDiff-SANA branch.

Distinct from the legacy inference script:
  - supports RAM/DAPE targeted prompts
  - keeps the original full-image protocol
"""

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Make project root importable when running `python osediff_sana/inference_osediff_sana.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from osediff_sana.prompt_utils import TargetedPromptExtractor, encode_sana_prompts
from osediff_sana.hf_compat import import_sana_pipeline, patch_hf_cache_home


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


def _round_to_multiple(x, m):
    return max(m, int(round(x / m) * m))


def parse_device(device_like: str | torch.device | None, fallback: str = "cpu") -> torch.device:
    if isinstance(device_like, torch.device):
        return device_like
    if device_like is None or str(device_like).strip() == "":
        return torch.device(fallback)
    return torch.device(str(device_like))


def sync_cuda_devices(*devices: torch.device):
    seen = set()
    for device in devices:
        if device.type != "cuda":
            continue
        key = (device.type, device.index)
        if key in seen:
            continue
        seen.add(key)
        torch.cuda.synchronize(device)


def clear_cuda_devices(*devices: torch.device):
    gc.collect()
    seen = set()
    for device in devices:
        if device.type != "cuda":
            continue
        key = (device.type, device.index)
        if key in seen:
            continue
        seen.add(key)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def preprocess_lq_image(img, image_size, keep_original_size=False, upscale_factor=4, align_multiple=32):
    if keep_original_size:
        w, h = img.size
        target_w = int(w * upscale_factor)
        target_h = int(h * upscale_factor)
    else:
        target_w = int(image_size)
        target_h = int(image_size)

    proc_w = _round_to_multiple(target_w, align_multiple)
    proc_h = _round_to_multiple(target_h, align_multiple)
    proc = img.resize((proc_w, proc_h), Image.BICUBIC)
    to_tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    return to_tensor(proc), (target_w, target_h)


def load_model(sana_path, lora_path, vae_device, dit_device, prompt_device):
    patch_hf_cache_home()
    from peft import PeftModel
    SanaPipeline = import_sana_pipeline()

    print(f"[INFO] Loading SANA from: {sana_path}")
    pipe = SanaPipeline.from_pretrained(sana_path, torch_dtype=torch.float16)

    vae = pipe.vae.eval().to(vae_device)
    transformer = pipe.transformer.to(dit_device)
    scheduler = pipe.scheduler
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder.to(prompt_device).eval()

    if lora_path and os.path.exists(lora_path):
        print(f"[INFO] Loading LoRA weights from: {lora_path}")
        transformer = PeftModel.from_pretrained(transformer, lora_path).to(dit_device)
        transformer.enable_adapter_layers()
    else:
        print("[WARN] No LoRA weights loaded. Using base SANA model.")

    for p in vae.parameters():
        p.requires_grad_(False)
    for p in transformer.parameters():
        p.requires_grad_(False)

    vae_config = vae.config
    scaling_factor = getattr(vae_config, "scaling_factor", 1.0)
    shift_factor = getattr(vae_config, "shift_factor", 0.0)
    timestep_scale = float(getattr(transformer.config, "timestep_scale", 1.0))

    return vae, transformer, scheduler, tokenizer, text_encoder, scaling_factor, shift_factor, timestep_scale


def encode_prompt_batch(tokenizer, text_encoder, prompts, prompt_device):
    return encode_sana_prompts(tokenizer, text_encoder, prompts, prompt_device)


@torch.no_grad()
def super_resolve(
    vae,
    transformer,
    scheduler,
    tokenizer,
    text_encoder,
    prompt_extractor,
    prompt_suffix,
    lq_tensor,
    prompt_tensor,
    gen_timestep,
    num_train_timesteps,
    scaling_factor,
    shift_factor,
    timestep_scale,
    vae_device,
    dit_device,
    prompt_device,
):
    lq_tensor_b = lq_tensor.unsqueeze(0).to(vae_device, dtype=torch.float16)
    B = 1

    if prompt_tensor is not None:
        prompt_tensor_b = prompt_tensor.unsqueeze(0).to(prompt_device, dtype=torch.float16)
        prompt_01 = prompt_tensor_b.float().clamp(0, 1)
    else:
        prompt_tensor_b = lq_tensor.unsqueeze(0).to(prompt_device, dtype=torch.float16)
        prompt_01 = prompt_tensor_b.float() * 0.5 + 0.5
    prompts = prompt_extractor(prompt_01, prompt_suffix=prompt_suffix)
    text_embeds, text_mask = encode_prompt_batch(tokenizer, text_encoder, prompts, prompt_device)

    encoded = vae.encode(lq_tensor_b)
    if hasattr(encoded, "latent"):
        raw = encoded.latent
    elif hasattr(encoded, "latent_dist"):
        raw = encoded.latent_dist.sample()
    else:
        raw = encoded[0] if isinstance(encoded, (tuple, list)) else encoded
    z_lq = (raw - shift_factor) * scaling_factor
    z_lq = z_lq.to(dit_device, dtype=torch.float16)

    scheduler.set_timesteps(num_train_timesteps, device=dit_device)
    timesteps = scheduler.timesteps
    sigmas = scheduler.sigmas[:-1]
    idx = max(0, min(int(gen_timestep), timesteps.shape[0] - 1))
    t = timesteps[idx].expand(B).to(device=dit_device, dtype=torch.float32)
    sigma = sigmas[idx].view(-1, 1, 1, 1).to(device=dit_device, dtype=z_lq.dtype)

    te = text_embeds.expand(B, -1, -1).to(device=dit_device, dtype=z_lq.dtype)
    tm = text_mask.expand(B, -1).to(device=dit_device)

    out = transformer(
        hidden_states=z_lq,
        timestep=t * timestep_scale,
        encoder_hidden_states=te,
        encoder_attention_mask=tm,
    )
    v_pred = out.sample if hasattr(out, "sample") else (out[0] if isinstance(out, tuple) else out)
    z_sr = z_lq - sigma * v_pred

    vae_latent = (z_sr / scaling_factor + shift_factor).to(device=vae_device, dtype=torch.float16)
    decoded = vae.decode(vae_latent)
    sr_img = decoded.sample if hasattr(decoded, "sample") else (decoded[0] if isinstance(decoded, tuple) else decoded)
    sr_img = sr_img.squeeze(0).float().clamp(-1, 1) * 0.5 + 0.5
    return sr_img, prompts[0]


def main():
    parser = argparse.ArgumentParser(description="OSEDiff-SANA inference")
    parser.add_argument("--sana_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--input", type=str, required=True, help="Input image or folder")
    parser.add_argument("--output", type=str, default="./output_sr")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--keep_original_size", action="store_true")
    parser.add_argument("--upscale_factor", type=int, default=4)
    parser.add_argument("--align_multiple", type=int, default=32)
    parser.add_argument("--gen_timestep", type=int, default=999)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--ram_path", type=str, required=True)
    parser.add_argument("--ram_ft_path", type=str, default="")
    parser.add_argument("--prompt_suffix", type=str, default="")
    parser.add_argument("--prompt_format", choices=["tags_only", "tags_suffix", "restoration_instruction"], default="tags_suffix")
    parser.add_argument("--instruction_template_mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--instruction_template_id", type=int, default=0)
    parser.add_argument("--preserve_terms", nargs="*", default=[])
    parser.add_argument("--negative_terms", nargs="*", default=[])
    parser.add_argument("--save_prompts", action="store_true")
    parser.add_argument("--vae_device", type=str, default=None, help="Device for VAE encode/decode, e.g. cuda:2")
    parser.add_argument("--dit_device", type=str, default=None, help="Device for DiT/LoRA, e.g. cuda:3")
    parser.add_argument("--prompt_device", type=str, default=None, help="Device for RAM + text encoder, e.g. cuda:4")
    args = parser.parse_args()

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    vae_device = parse_device(args.vae_device, fallback=default_device)
    dit_device = parse_device(args.dit_device, fallback=str(vae_device))
    prompt_device = parse_device(args.prompt_device, fallback=str(dit_device))
    os.makedirs(args.output, exist_ok=True)
    print(f"[INFO] VAE device: {vae_device}")
    print(f"[INFO] DiT device: {dit_device}")
    print(f"[INFO] Prompt device: {prompt_device}")

    vae, transformer, scheduler, tokenizer, text_encoder, scaling_factor, shift_factor, timestep_scale = load_model(
        args.sana_path, args.lora_path, vae_device, dit_device, prompt_device
    )
    prompt_extractor = TargetedPromptExtractor(
        ram_path=args.ram_path,
        ram_ft_path=args.ram_ft_path,
        device=str(prompt_device),
        dtype=torch.float16,
        prompt_format=args.prompt_format,
        instruction_template_mode=args.instruction_template_mode,
        instruction_template_id=args.instruction_template_id,
        preserve_terms=args.preserve_terms,
        negative_terms=args.negative_terms,
    )

    input_path = Path(args.input)
    if input_path.is_file():
        image_files = [input_path]
    else:
        image_files = sorted([f for f in input_path.iterdir() if f.suffix.lower() in IMAGE_EXTS])

    txt_dir = Path(args.output) / "txt"
    if args.save_prompts:
        txt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Processing {len(image_files)} images...")
    times = []
    for img_path in tqdm(image_files):
        img = Image.open(img_path).convert("RGB")
        lq_tensor, target_size = preprocess_lq_image(
            img,
            image_size=args.image_size,
            keep_original_size=args.keep_original_size,
            upscale_factor=args.upscale_factor,
            align_multiple=args.align_multiple,
        )

        start = time.time()
        sr_tensor, prompt = super_resolve(
            vae,
            transformer,
            scheduler,
            tokenizer,
            text_encoder,
            prompt_extractor,
            args.prompt_suffix,
            lq_tensor,
            None,
            args.gen_timestep,
            args.num_train_timesteps,
            scaling_factor,
            shift_factor,
            timestep_scale,
            vae_device,
            dit_device,
            prompt_device,
        )
        sync_cuda_devices(vae_device, dit_device, prompt_device)
        times.append(time.time() - start)

        sr_img = transforms.ToPILImage()(sr_tensor.cpu())
        if sr_img.size != target_size:
            sr_img = sr_img.resize(target_size, Image.BICUBIC)
        save_path = Path(args.output) / f"{img_path.stem}_sr.png"
        sr_img.save(save_path)

        if args.save_prompts:
            with open(txt_dir / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
                f.write(prompt)

    if times:
        print(f"[DONE] Average inference time: {sum(times) / len(times):.3f}s per image")
        print(f"[DONE] Results saved to: {args.output}")

    clear_cuda_devices(vae_device, dit_device, prompt_device)


if __name__ == "__main__":
    main()
