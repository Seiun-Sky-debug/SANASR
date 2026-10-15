"""
Evaluation script for the OSEDiff-SANA branch.

Supports both:
  - full-image evaluation (legacy protocol)
  - patch evaluation (e.g. center crop 256x256) for OSEDiff / LinearSR fairness
"""

import argparse
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

try:
    import pyiqa
except ImportError:
    raise ImportError("请先安装 pyiqa: pip install pyiqa")

# Make project root importable when running `python osediff_sana/evaluate_osediff_sana.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from osediff_sana.inference_osediff_sana import (
    IMAGE_EXTS,
    clear_cuda_devices,
    load_model,
    parse_device,
    preprocess_lq_image,
    sync_cuda_devices,
    super_resolve,
)
from osediff_sana.prompt_utils import TargetedPromptExtractor


def match_reference_file(source_file: Path, ref_map):
    stem = source_file.stem.replace("_sr", "")
    if stem in ref_map:
        return ref_map[stem]
    if source_file.stem in ref_map:
        return ref_map[source_file.stem]

    def normalize_stem(name: str) -> str:
        return (
            name.replace("_LR4", "")
            .replace("_LR3", "")
            .replace("_LR2", "")
            .replace("_HR", "")
            .replace("_hr", "")
            .replace("_lr", "")
            .replace("_4x", "")
            .replace("_3x", "")
            .replace("_2x", "")
            .replace("_1x", "")
            .replace("_x4", "")
            .replace("_x3", "")
            .replace("_x2", "")
            .replace("_x1", "")
        )

    clean_stem = normalize_stem(stem)
    for ref_stem, ref_file in ref_map.items():
        clean_ref = normalize_stem(ref_stem)
        if clean_ref == clean_stem:
            return ref_file
    return None


def center_crop_pil(img: Image.Image, patch_size: int) -> Image.Image:
    w, h = img.size
    if w < patch_size or h < patch_size:
        img = img.resize((max(w, patch_size), max(h, patch_size)), Image.LANCZOS)
        w, h = img.size
    left = (w - patch_size) // 2
    top = (h - patch_size) // 2
    right = left + patch_size
    bottom = top + patch_size
    return img.crop((left, top, right, bottom))


class MetricCalculator:
    FR_METRICS = {"psnr", "ssim", "lpips", "dists"}
    NR_METRICS = {"maniqa", "musiq", "clipiqa", "niqe"}

    def __init__(self, metric_names, device, test_y_channel=True):
        self.device = device
        self.metrics = OrderedDict()
        self.cpu_fallback_metrics = {}
        self.scores = {name: [] for name in metric_names}
        for name in metric_names:
            lower = name.lower()
            if lower in ("psnr", "ssim"):
                m = pyiqa.create_metric(
                    lower,
                    test_y_channel=test_y_channel,
                    color_space="ycbcr",
                    device=device,
                )
            elif lower == "maniqa":
                m = pyiqa.create_metric("maniqa-pipal", device=device)
            else:
                m = pyiqa.create_metric(lower, device=device)
            self.metrics[lower] = m
            print(f"  [Metric] {lower:10s}  |  {'lower_better' if m.lower_better else 'higher_better'}")

    def _compute_metric_score(self, name, metric, sr_tensor, hq_tensor=None):
        if name in self.FR_METRICS:
            return metric(sr_tensor, hq_tensor).item()
        return metric(sr_tensor).item()

    def _get_cpu_fallback_metric(self, name):
        if name in self.cpu_fallback_metrics:
            return self.cpu_fallback_metrics[name]
        if name in ("psnr", "ssim"):
            m = pyiqa.create_metric(
                name,
                test_y_channel=True,
                color_space="ycbcr",
                device="cpu",
            )
        elif name == "maniqa":
            m = pyiqa.create_metric("maniqa-pipal", device="cpu")
        else:
            m = pyiqa.create_metric(name, device="cpu")
        self.cpu_fallback_metrics[name] = m
        return m

    def update(self, sr_tensor, hq_tensor=None):
        for name, metric in self.metrics.items():
            if name in self.FR_METRICS and hq_tensor is None:
                continue
            try:
                score = self._compute_metric_score(name, metric, sr_tensor, hq_tensor)
            except Exception as e:
                if name != "niqe":
                    raise
                print(f"[WARN] NIQE failed on {self.device}: {e}; retrying on CPU.")
                cpu_metric = self._get_cpu_fallback_metric(name)
                sr_cpu = sr_tensor.detach().to("cpu")
                hq_cpu = hq_tensor.detach().to("cpu") if hq_tensor is not None else None
                score = self._compute_metric_score(name, cpu_metric, sr_cpu, hq_cpu)
            self.scores[name].append(score)

    def summarize(self):
        results = OrderedDict()
        for name, vals in self.scores.items():
            if vals:
                results[name] = np.mean(vals)
        return results

    def print_results(self, results, title="Evaluation Results"):
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"  {'Metric':<12s}  {'Value':>10s}  {'Direction':>14s}")
        print(f"  {'-'*40}")
        for name, val in results.items():
            metric = self.metrics.get(name)
            direction = "↓ lower better" if (metric and metric.lower_better) else "↑ higher better"
            print(f"  {name:<12s}  {val:>10.4f}  {direction:>14s}")
        print(f"{'='*60}\n")


@torch.no_grad()
def run_sr_inference(
    sana_path,
    lora_path,
    lq_dir,
    hq_dir,
    output_dir,
    image_size,
    gen_timestep,
    num_train_timesteps,
    keep_original_size,
    upscale_factor,
    align_multiple,
    ram_path,
    ram_ft_path,
    prompt_source,
    prompt_suffix,
    prompt_format,
    instruction_template_mode,
    instruction_template_id,
    preserve_terms,
    negative_terms,
    save_prompts,
    vae_device,
    dit_device,
    prompt_device,
):
    vae, transformer, scheduler, tokenizer, text_encoder, scaling_factor, shift_factor, timestep_scale = load_model(
        sana_path, lora_path, vae_device, dit_device, prompt_device
    )
    prompt_extractor = TargetedPromptExtractor(
        ram_path=ram_path,
        ram_ft_path=ram_ft_path,
        device=str(prompt_device),
        dtype=torch.float16,
        prompt_format=prompt_format,
        instruction_template_mode=instruction_template_mode,
        instruction_template_id=instruction_template_id,
        preserve_terms=preserve_terms,
        negative_terms=negative_terms,
    )

    lq_path = Path(lq_dir)
    lq_files = sorted([f for f in lq_path.iterdir() if f.suffix.lower() in IMAGE_EXTS])
    hq_map = None
    if prompt_source == "hq":
        if not hq_dir:
            raise ValueError("hq_dir is required when prompt_source='hq'")
        hq_path = Path(hq_dir)
        hq_files = sorted([f for f in hq_path.iterdir() if f.suffix.lower() in IMAGE_EXTS])
        hq_map = {f.stem: f for f in hq_files}
    os.makedirs(output_dir, exist_ok=True)
    txt_dir = Path(output_dir) / "txt"
    if save_prompts:
        txt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Running SR on {len(lq_files)} images...")
    for f in tqdm(lq_files, desc="SR Inference"):
        img = Image.open(f).convert("RGB")
        lq_tensor, target_size = preprocess_lq_image(
            img,
            image_size=image_size,
            keep_original_size=keep_original_size,
            upscale_factor=upscale_factor,
            align_multiple=align_multiple,
        )
        prompt_tensor = None
        if prompt_source == "hq":
            prompt_ref = match_reference_file(f, hq_map)
            if prompt_ref is None:
                raise FileNotFoundError(f"Failed to find matching HQ prompt image for {f.name}")
            prompt_img = Image.open(prompt_ref).convert("RGB")
            prompt_tensor = transforms.ToTensor()(prompt_img)
        sr_tensor, prompt = super_resolve(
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
        )
        sync_cuda_devices(vae_device, dit_device, prompt_device)
        sr_pil = transforms.ToPILImage()(sr_tensor.cpu())
        if sr_pil.size != target_size:
            sr_pil = sr_pil.resize(target_size, Image.BICUBIC)
        sr_pil.save(Path(output_dir) / f"{f.stem}.png")
        if save_prompts:
            with open(txt_dir / f"{f.stem}.txt", "w", encoding="utf-8") as fp:
                fp.write(prompt)
    del vae, transformer, tokenizer, text_encoder, prompt_extractor
    clear_cuda_devices(vae_device, dit_device, prompt_device)
    print(f"[INFO] SR results saved to: {output_dir}")
    return output_dir


def evaluate_folders(sr_dir, hq_dir, metric_names, device, test_y_channel=True, eval_mode="full", patch_size=256):
    sr_path = Path(sr_dir)
    hq_path = Path(hq_dir) if hq_dir else None

    sr_files = sorted([f for f in sr_path.iterdir() if f.suffix.lower() in IMAGE_EXTS])
    hq_files = sorted([f for f in hq_path.iterdir() if f.suffix.lower() in IMAGE_EXTS]) if hq_path and hq_path.exists() else None

    if hq_files:
        hq_map = {f.stem: f for f in hq_files}
        paired = []
        for sf in sr_files:
            hq_match = match_reference_file(sf, hq_map)
            if hq_match is not None:
                paired.append((sf, hq_match))
        if not paired:
            min_n = min(len(sr_files), len(hq_files))
            paired = list(zip(sr_files[:min_n], hq_files[:min_n]))
        print(f"[INFO] Matched {len(paired)} SR-HQ pairs")
    else:
        paired = [(sf, None) for sf in sr_files]
        print(f"[INFO] No HQ dir provided, computing NR metrics on {len(sr_files)} images")

    calc = MetricCalculator(metric_names, device, test_y_channel)
    to_tensor = transforms.ToTensor()

    for sr_file, hq_file in tqdm(paired, desc="Evaluating"):
        sr_img = Image.open(sr_file).convert("RGB")
        hq_img = Image.open(hq_file).convert("RGB") if hq_file else None
        if hq_img and hq_img.size != sr_img.size:
            hq_img = hq_img.resize(sr_img.size, Image.LANCZOS)

        if eval_mode == "patch":
            sr_img = center_crop_pil(sr_img, patch_size)
            if hq_img:
                hq_img = center_crop_pil(hq_img, patch_size)

        sr_t = to_tensor(sr_img).unsqueeze(0).to(device)
        hq_t = to_tensor(hq_img).unsqueeze(0).to(device) if hq_img else None
        calc.update(sr_t, hq_t)

    title = f"OSEDiff-SANA Evaluation ({eval_mode}, {len(paired)} images)"
    results = calc.summarize()
    calc.print_results(results, title=title)
    return results


def main():
    parser = argparse.ArgumentParser(description="OSEDiff-SANA Evaluation")
    parser.add_argument("--sr_dir", type=str, default=None)
    parser.add_argument("--sana_path", type=str, default=None)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--lq_dir", type=str, default=None)
    parser.add_argument("--hq_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./eval_output")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--keep_original_size", action="store_true")
    parser.add_argument("--upscale_factor", type=int, default=4)
    parser.add_argument("--align_multiple", type=int, default=32)
    parser.add_argument("--gen_timestep", type=int, default=999)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--metrics", nargs="+", default=["psnr", "ssim", "lpips", "dists", "maniqa", "musiq", "clipiqa", "niqe"])
    parser.add_argument("--test_y_channel", action="store_true", default=True)
    parser.add_argument("--no_test_y_channel", action="store_false", dest="test_y_channel")
    parser.add_argument("--save_csv", type=str, default=None)
    parser.add_argument("--eval_mode", choices=["full", "patch"], default="full")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--ram_path", type=str, default="")
    parser.add_argument("--ram_ft_path", type=str, default="")
    parser.add_argument("--prompt_source", choices=["hq", "lq"], default="lq")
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
    parser.add_argument("--metric_device", type=str, default=None, help="Device for metric computation")
    args = parser.parse_args()

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    vae_device = parse_device(args.vae_device, fallback=default_device)
    dit_device = parse_device(args.dit_device, fallback=str(vae_device))
    prompt_device = parse_device(args.prompt_device, fallback=str(dit_device))
    metric_device = parse_device(args.metric_device, fallback=str(dit_device))
    print(f"[INFO] VAE device: {vae_device}")
    print(f"[INFO] DiT device: {dit_device}")
    print(f"[INFO] Prompt device: {prompt_device}")
    print(f"[INFO] Metric device: {metric_device}")
    print(f"[INFO] Metrics: {args.metrics}")
    print(f"[INFO] Eval mode: {args.eval_mode}")

    sr_dir = args.sr_dir
    if sr_dir is None and args.lq_dir:
        if not args.sana_path:
            parser.error("--sana_path is required when using --lq_dir")
        if not args.ram_path:
            parser.error("--ram_path is required when generating targeted prompts during inference")
        sr_dir = os.path.join(args.output_dir, "sr_results")
        sr_dir = run_sr_inference(
            sana_path=args.sana_path,
            lora_path=args.lora_path,
            lq_dir=args.lq_dir,
            hq_dir=args.hq_dir,
            output_dir=sr_dir,
            image_size=args.image_size,
            gen_timestep=args.gen_timestep,
            num_train_timesteps=args.num_train_timesteps,
            keep_original_size=args.keep_original_size,
            upscale_factor=args.upscale_factor,
            align_multiple=args.align_multiple,
            ram_path=args.ram_path,
            ram_ft_path=args.ram_ft_path,
            prompt_source=args.prompt_source,
            prompt_suffix=args.prompt_suffix,
            prompt_format=args.prompt_format,
            instruction_template_mode=args.instruction_template_mode,
            instruction_template_id=args.instruction_template_id,
            preserve_terms=args.preserve_terms,
            negative_terms=args.negative_terms,
            save_prompts=args.save_prompts,
            vae_device=vae_device,
            dit_device=dit_device,
            prompt_device=prompt_device,
        )
    elif sr_dir is None:
        parser.error("Must provide either --sr_dir or --lq_dir")

    results = evaluate_folders(
        sr_dir=sr_dir,
        hq_dir=args.hq_dir,
        metric_names=args.metrics,
        device=metric_device,
        test_y_channel=args.test_y_channel,
        eval_mode=args.eval_mode,
        patch_size=args.patch_size,
    )

    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
        import csv

        with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in results.items():
                writer.writerow([k, f"{v:.6f}"])
        print(f"[INFO] Results saved to: {args.save_csv}")


if __name__ == "__main__":
    main()
