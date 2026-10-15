"""
OBS-Diff style structured pruning for the targeted-prompt OSEDiff-SANA branch.

Unlike `prune_obsdiff_structured.py`, this calibration path uses the same
RAM/DAPE targeted prompts as `osediff_sana` training / inference so block
saliency is estimated under the correct text-conditioning distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict

# Make project root importable when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from osediff_sana.hf_compat import import_sana_pipeline, patch_hf_cache_home

patch_hf_cache_home()
from torch.utils.data import DataLoader
from tqdm import tqdm

SanaPipeline = import_sana_pipeline()

try:
    import lpips
except ImportError as e:
    raise ImportError("Please install lpips first: pip install lpips") from e

from osediff_sana.sana_sr import SanaSRModel
from osediff_sana.perceptual_losses import DinoPerceptualLoss
from osediff_sana.prompt_utils import (
    TargetedPromptExtractor,
    encode_sana_prompts,
    select_prompt_images,
)
from osediff_sana.prune_shared import (
    _set_field,
    _slice_container,
    build_train_dataset,
    choose_keep_indices_by_mode,
    choose_keep_n_by_target,
    compute_calib_loss,
    count_params,
    find_blocklist_ref,
    load_config,
    try_set_depth_config,
)


def parse_torch_dtype(name: str | None, default: torch.dtype = torch.float32) -> torch.dtype:
    if not name:
        return default
    dtype_map = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = str(name).strip().lower()
    if key not in dtype_map:
        raise ValueError(f"Unsupported dtype: {name}")
    return dtype_map[key]


def resolve_lora_dir(path_str: str):
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_file():
        if path.name == "adapter_model.safetensors":
            return str(path.parent)
        return None

    candidates = [path, path / "lora", path / "generator_lora"]
    for cand in candidates:
        if cand.exists() and (cand / "adapter_model.safetensors").exists():
            return str(cand)
    return None


def encode_prompt_batch(pipe: SanaPipeline, prompts, device: torch.device):
    return encode_sana_prompts(pipe.tokenizer, pipe.text_encoder, prompts, device)


def main():
    parser = argparse.ArgumentParser(description="OBS-Diff structured pruning for targeted-prompt OSEDiff-SANA")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sanasr_prune.yaml",
    )
    parser.add_argument("--sana_path", type=str, required=True)
    parser.add_argument("--init_lora_path", type=str, default="", help="Optional LoRA merged into the model before pruning")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target_params_billion", type=float, default=0.4)
    parser.add_argument("--keep_blocks", type=int, default=0, help="Manual keep block count; 0 means auto by target")
    parser.add_argument("--keep_first_last", action="store_true", help="Always keep first/last transformer block")
    parser.add_argument(
        "--selection_mode",
        type=str,
        default="saliency",
        choices=["saliency", "tail", "uniform", "random"],
        help="Block selection strategy under the same parameter budget",
    )
    parser.add_argument("--random_seed", type=int, default=123, help="Random seed used when selection_mode=random")
    parser.add_argument("--calib_steps", type=int, default=400)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--override_batch_size", type=int, default=1)
    parser.add_argument("--override_img_loss_batch_size", type=int, default=1)
    parser.add_argument("--train_dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--ram_path", type=str, default="")
    parser.add_argument("--ram_ft_path", type=str, default="")
    parser.add_argument("--prompt_source", choices=["hq", "lq"], default="")
    parser.add_argument("--prompt_suffix", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc = cfg["training"]
    if args.override_batch_size > 0:
        tc["batch_size"] = int(args.override_batch_size)
    if args.override_img_loss_batch_size > 0:
        tc["img_loss_batch_size"] = int(args.override_img_loss_batch_size)

    prompt_cfg = cfg.get("prompting", {})
    ram_path = args.ram_path or prompt_cfg.get("ram_path", "")
    ram_ft_path = args.ram_ft_path or prompt_cfg.get("ram_ft_path", "")
    prompt_source = args.prompt_source or prompt_cfg.get("prompt_source", "hq")
    prompt_suffix = args.prompt_suffix if args.prompt_suffix is not None else prompt_cfg.get("prompt_suffix", "")
    if not ram_path:
        parser.error("Targeted-prompt pruning requires --ram_path or prompting.ram_path in config")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    train_dtype = dtype_map[args.train_dtype]

    print(f"[INFO] Loading pipeline: {args.sana_path}")
    pipe = SanaPipeline.from_pretrained(args.sana_path, torch_dtype=torch.float16)
    pipe.vae = pipe.vae.eval().to(device)
    pipe.transformer = pipe.transformer.to(device=device, dtype=train_dtype)
    pipe.text_encoder = pipe.text_encoder.to(device).eval()
    if args.gradient_checkpointing and hasattr(pipe.transformer, "enable_gradient_checkpointing"):
        pipe.transformer.enable_gradient_checkpointing()
        print("[INFO] Enabled transformer gradient checkpointing")

    init_lora_path = resolve_lora_dir(args.init_lora_path)
    if init_lora_path:
        from peft import PeftModel

        print(f"[INFO] Merging init LoRA: {init_lora_path}")
        peft_model = PeftModel.from_pretrained(pipe.transformer, init_lora_path).to(device)
        pipe.transformer = peft_model.merge_and_unload().to(device=device, dtype=train_dtype)

    prompt_extractor = TargetedPromptExtractor(
        ram_path=ram_path,
        ram_ft_path=ram_ft_path,
        device=str(device),
        dtype=torch.float16,
    )

    for p in pipe.vae.parameters():
        p.requires_grad_(False)
    for p in pipe.text_encoder.parameters():
        p.requires_grad_(False)
    for p in pipe.transformer.parameters():
        p.requires_grad_(True)

    blk_ref = find_blocklist_ref(pipe.transformer)
    n_blocks = len(blk_ref.indices)
    print(f"[INFO] Found block list: {blk_ref.qualname} (n={n_blocks})")

    total_params_before = count_params(pipe.transformer)
    block_param_counts = [count_params(blk_ref.container_obj[i]) for i in blk_ref.indices]
    target_params = int(args.target_params_billion * 1e9)
    if args.keep_blocks > 0:
        keep_n = int(args.keep_blocks)
    else:
        keep_n = choose_keep_n_by_target(
            total_params=total_params_before,
            block_param_counts=block_param_counts,
            target_params=target_params,
        )
    keep_n = max(1, min(n_blocks, keep_n))
    print(
        f"[INFO] Transformer params before: {total_params_before:,} ({total_params_before/1e9:.3f}B), "
        f"target_keep={keep_n}/{n_blocks}"
    )
    print(f"[INFO] Prompt source: {prompt_source}")
    print(f"[INFO] Prompt suffix: {prompt_suffix}")

    model = SanaSRModel(
        vae=pipe.vae,
        transformer=pipe.transformer,
        scheduler=pipe.scheduler,
        vae_config=pipe.vae.config,
        num_train_timesteps=tc["num_train_timesteps"],
    ).to(device)

    train_dataset = build_train_dataset(cfg["data"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=tc["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    print(
        f"[DATA] calib samples={len(train_dataset)}, batch={tc['batch_size']}, "
        f"img_loss_bs={tc.get('img_loss_batch_size', tc['batch_size'])}, steps={args.calib_steps}"
    )

    lambda_lpips = float(tc.get("lambda_lpips", 2.0))
    lambda_dino = float(tc.get("lambda_dino", 0.0))

    lpips_model = None
    if lambda_lpips > 0:
        lpips_model = lpips.LPIPS(net="vgg").to(device).eval()
        for p in lpips_model.parameters():
            p.requires_grad_(False)

    dino_model = None
    if lambda_dino > 0:
        dino_model_name = tc.get("dino_model_name_or_path", "facebook/dinov2-large")
        dino_dtype = parse_torch_dtype(tc.get("dino_dtype", "fp32"), default=torch.float32)
        dino_layers = tc.get("dino_layer_indices", [-4, -1])
        print(f"[INFO] Loading DINO perceptual backbone for pruning: {dino_model_name}")
        dino_model = DinoPerceptualLoss(
            model_name_or_path=dino_model_name,
            layer_indices=dino_layers,
            use_cls_token=bool(tc.get("dino_use_cls_token", False)),
            normalize_features=bool(tc.get("dino_normalize_features", True)),
            dtype=dino_dtype,
        ).to(device).eval()

    block_scores = [0.0 for _ in range(n_blocks)]
    if args.selection_mode == "saliency":
        fisher_diag: Dict[str, torch.Tensor] = {}
        for name, param in model.transformer.named_parameters():
            if param.ndim >= 2:
                fisher_diag[name] = torch.zeros_like(param, dtype=torch.float32, device="cpu")

        model.transformer.train()
        data_iter = iter(train_loader)
        pbar = tqdm(range(args.calib_steps), desc="OBS-targeted-calibration")
        for step in pbar:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            hq_01 = batch["hq"].float() * 0.5 + 0.5
            lq_01 = batch["lq"].float() * 0.5 + 0.5
            prompt_imgs = select_prompt_images(hq_01, lq_01, prompt_source)
            prompts = prompt_extractor(prompt_imgs, prompt_suffix=prompt_suffix)
            te, tm = encode_prompt_batch(pipe, prompts, device)

            for param in model.transformer.parameters():
                param.grad = None

            loss, tw, detail = compute_calib_loss(
                model=model,
                lpips_model=lpips_model,
                dino_model=dino_model,
                batch=batch,
                text_embeds=te,
                text_mask=tm,
                cfg=cfg,
                device=device,
            )
            if not torch.isfinite(loss.detach()):
                raise RuntimeError(
                    f"Non-finite calibration loss at step={step+1}: "
                    f"loss={float(loss.detach())}, "
                    f"L2={detail['loss_l2']}, LPIPS={detail['loss_lpips']}, "
                    f"DINO={detail['loss_dino']}, VSD={detail['loss_vsd']}, "
                    f"prompt={prompts[0] if prompts else ''}"
                )
            loss.backward()

            with torch.no_grad():
                for name, param in model.transformer.named_parameters():
                    if name not in fisher_diag or param.grad is None:
                        continue
                    fisher_diag[name].add_(param.grad.detach().float().pow(2).cpu() * float(tw))

            if (step + 1) % 20 == 0:
                preview = prompts[0][:96] if prompts else ""
                pbar.set_postfix_str(
                    f"loss={float(loss.item()):.4f} tw={tw:.3f} "
                    f"L2={detail['loss_l2']:.4f} LPIPS={detail['loss_lpips']:.4f} "
                    f"DINO={detail['loss_dino']:.4f} VSD={detail['loss_vsd']:.4f} "
                    f"prompt={preview}"
                )

        for name in fisher_diag:
            fisher_diag[name].div_(max(1, args.calib_steps))

        prefix_to_local = {}
        for bi, real_idx in enumerate(blk_ref.indices):
            prefix_to_local[f"{blk_ref.qualname}.{real_idx}."] = bi

        with torch.no_grad():
            for name, param in model.transformer.named_parameters():
                bi = None
                for pref, idx in prefix_to_local.items():
                    if name.startswith(pref):
                        bi = idx
                        break
                if bi is None:
                    continue
                h = fisher_diag.get(name, None)
                if h is None:
                    continue
                w = param.detach().float().cpu()
                sal = (w.pow(2) / (h + float(args.eps))).sum().item()
                block_scores[bi] += float(sal)

    keep_local_idx = choose_keep_indices_by_mode(
        n=n_blocks,
        keep_n=keep_n,
        mode=args.selection_mode,
        keep_first_last=bool(args.keep_first_last),
        block_scores=block_scores if args.selection_mode == "saliency" else None,
        random_seed=args.random_seed,
    )
    keep_real_idx = [blk_ref.indices[i] for i in keep_local_idx]
    print(f"[INFO] Keep local idx: {keep_local_idx}")
    print(f"[INFO] Keep real idx: {keep_real_idx}")

    new_container = _slice_container(blk_ref.container_obj, keep_real_idx)
    _set_field(blk_ref.parent_obj, blk_ref.field_name, new_container)
    try_set_depth_config(pipe.transformer, len(keep_real_idx))
    cfg_num_layers = getattr(getattr(pipe.transformer, "config", None), "num_layers", None)
    print(f"[INFO] Transformer config num_layers after prune: {cfg_num_layers}")

    total_params_after = count_params(pipe.transformer)
    print(f"[INFO] Transformer params after: {total_params_after:,} ({total_params_after/1e9:.3f}B)")

    os.makedirs(args.output_path, exist_ok=True)
    pipe.save_pretrained(args.output_path)

    report = {
        "method": "obsdiff_structured_depth_one_shot_targeted_prompt",
        "sana_path": args.sana_path,
        "init_lora_path": init_lora_path or args.init_lora_path,
        "output_path": args.output_path,
        "target_params_billion": args.target_params_billion,
        "selection_mode": args.selection_mode,
        "random_seed": args.random_seed,
        "calib_steps": args.calib_steps,
        "keep_blocks": len(keep_real_idx),
        "num_blocks_before": n_blocks,
        "keep_local_indices": keep_local_idx,
        "keep_real_indices": keep_real_idx,
        "block_scores": block_scores,
        "transformer_params_before": total_params_before,
        "transformer_params_after": total_params_after,
        "transformer_params_before_billion": total_params_before / 1e9,
        "transformer_params_after_billion": total_params_after / 1e9,
        "prompting": {
            "ram_path": ram_path,
            "ram_ft_path": ram_ft_path,
            "prompt_source": prompt_source,
            "prompt_suffix": prompt_suffix,
        },
        "perceptual_loss": {
            "lambda_lpips": lambda_lpips,
            "lambda_dino": lambda_dino,
            "dino_model_name_or_path": tc.get("dino_model_name_or_path", ""),
            "dino_layer_indices": tc.get("dino_layer_indices", []),
            "dino_use_cls_token": bool(tc.get("dino_use_cls_token", False)),
            "dino_normalize_features": bool(tc.get("dino_normalize_features", True)),
        },
        "use_timestep_weight": bool(tc.get("use_timestep_weight", True)),
    }
    report_path = Path(args.output_path) / "obsdiff_structured_pruning_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[DONE] Saved structured-pruned model to: {args.output_path}")
    print(f"[DONE] Report: {report_path}")


if __name__ == "__main__":
    main()
