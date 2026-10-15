"""
Shared OBS-Diff structured pruning helpers for OSEDiff-SANA.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import ConcatDataset

try:
    import lpips  # noqa: F401
except ImportError:
    lpips = None

from osediff_sana.dataset import SRDataset


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_train_dataset(dc_data):
    main_train_dataset = SRDataset(
        hq_dir=dc_data["hq_dir"],
        lq_dir=dc_data.get("lq_dir") or None,
        image_size=dc_data["image_size"],
        scale_factor=dc_data["scale_factor"],
        is_train=True,
        use_osediff_degradation=dc_data.get("use_osediff_degradation", False),
    )
    realsr_hq = dc_data.get("realsr_train_hq_dir", "")
    if realsr_hq:
        realsr_train_dataset = SRDataset(
            hq_dir=realsr_hq,
            lq_dir=None,
            image_size=dc_data["image_size"],
            scale_factor=dc_data["scale_factor"],
            is_train=True,
            use_osediff_degradation=dc_data.get(
                "realsr_use_osediff_degradation", dc_data.get("use_osediff_degradation", True)
            ),
        )
        return ConcatDataset([main_train_dataset, realsr_train_dataset])
    return main_train_dataset


@dataclass
class BlockListRef:
    parent_obj: object
    field_name: str
    container_obj: object
    qualname: str
    indices: List[int]


def _candidate_score(name: str, n: int) -> Tuple[int, int]:
    name_bonus = 0
    lname = name.lower()
    if "transformer_blocks" in lname:
        name_bonus += 100
    elif "blocks" in lname:
        name_bonus += 50
    elif "layers" in lname:
        name_bonus += 30
    return (name_bonus, n)


def _resolve_obj_by_path(root: object, path: str):
    if not path:
        return root
    obj = root
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def _parent_and_field(root: object, full_path: str):
    parts = full_path.split(".")
    if len(parts) == 1:
        return root, parts[0]
    parent_path = ".".join(parts[:-1])
    field_name = parts[-1]
    parent_obj = _resolve_obj_by_path(root, parent_path)
    return parent_obj, field_name


def _set_field(parent_obj: object, field_name: str, value: object):
    if field_name.isdigit():
        parent_obj[int(field_name)] = value
    else:
        setattr(parent_obj, field_name, value)


def _slice_container(container: object, keep_idx: List[int]):
    if isinstance(container, nn.ModuleList):
        return nn.ModuleList([container[i] for i in keep_idx])
    if isinstance(container, nn.Sequential):
        return nn.Sequential(*[container[i] for i in keep_idx])
    if isinstance(container, list):
        return [container[i] for i in keep_idx]
    if isinstance(container, tuple):
        return tuple(container[i] for i in keep_idx)
    raise TypeError(f"Unsupported container type for pruning: {type(container)}")


def find_blocklist_ref(root: nn.Module) -> BlockListRef:
    group_to_indices: Dict[str, List[int]] = {}
    for qualname, _module in root.named_modules():
        if not qualname:
            continue
        parts = qualname.split(".")
        if not parts[-1].isdigit():
            continue
        idx = int(parts[-1])
        container_path = ".".join(parts[:-1])
        group_to_indices.setdefault(container_path, []).append(idx)

    candidates: List[BlockListRef] = []
    for container_path, idxs in group_to_indices.items():
        uniq = sorted(set(idxs))
        if len(uniq) < 8:
            continue
        try:
            container_obj = _resolve_obj_by_path(root, container_path)
        except Exception:
            continue
        if not isinstance(container_obj, (nn.ModuleList, nn.Sequential, list, tuple)):
            continue
        parent_obj, field_name = _parent_and_field(root, container_path)
        candidates.append(
            BlockListRef(
                parent_obj=parent_obj,
                field_name=field_name,
                container_obj=container_obj,
                qualname=container_path,
                indices=uniq,
            )
        )
    if not candidates:
        raise RuntimeError("Cannot find transformer blocks for structured pruning.")
    candidates.sort(key=lambda x: _candidate_score(x.qualname, len(x.indices)), reverse=True)
    return candidates[0]


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def choose_keep_n_by_target(total_params: int, block_param_counts: List[int], target_params: int) -> int:
    if target_params >= total_params:
        return len(block_param_counts)

    fixed_params = total_params - sum(block_param_counts)
    if fixed_params >= target_params:
        return 1

    avg_block = sum(block_param_counts) / max(1, len(block_param_counts))
    approx_keep = int((target_params - fixed_params) / avg_block)
    approx_keep = max(1, min(len(block_param_counts), approx_keep))

    best = 1
    for k in range(1, len(block_param_counts) + 1):
        est = fixed_params + int(avg_block * k)
        if est <= target_params:
            best = k
    return max(1, min(len(block_param_counts), max(best, approx_keep - 1)))


def try_set_depth_config(transformer: nn.Module, keep_n: int):
    if hasattr(transformer, "register_to_config"):
        try:
            transformer.register_to_config(num_layers=int(keep_n))
        except Exception:
            pass
    cfg = getattr(transformer, "config", None)
    if cfg is None:
        return
    for key in ("num_layers", "num_hidden_layers", "n_layers", "depth"):
        if hasattr(cfg, key):
            try:
                setattr(cfg, key, int(keep_n))
            except Exception:
                pass


def compute_calib_loss(model, lpips_model, dino_model, batch, text_embeds, text_mask, cfg, device):
    tc = cfg["training"]
    B = batch["lq"].shape[0]
    lq_img = batch["lq"].to(device, dtype=torch.float16)
    hq_img = batch["hq"].to(device, dtype=torch.float16)

    te = text_embeds.expand(B, -1, -1)
    tm = text_mask.expand(B, -1)

    z_lq = model.encode(lq_img)
    z_hq = model.encode(hq_img)
    z_fake = model.generate_fake_latent(z_lq, gen_timestep=tc["gen_timestep"], text_embeds=te, text_mask=tm)

    img_loss_bs = int(tc.get("img_loss_batch_size", B))
    img_loss_bs = max(1, min(B, img_loss_bs))
    if img_loss_bs < B:
        idx = torch.randperm(B, device=device)[:img_loss_bs]
        z_fake_img = z_fake[idx]
        hq_img_img = hq_img[idx]
    else:
        z_fake_img = z_fake
        hq_img_img = hq_img

    sr_img = model.decode(z_fake_img).clamp(-1, 1)
    sr_f = sr_img.float()
    hq_f = hq_img_img.float()
    sr_01 = sr_f * 0.5 + 0.5
    hq_01 = hq_f * 0.5 + 0.5

    loss_l2 = F.mse_loss(sr_f, hq_f)
    loss_lpips = (
        lpips_model(sr_f, hq_f).mean()
        if lpips_model is not None and float(tc.get("lambda_lpips", 0.0)) > 0
        else sr_f.new_tensor(0.0)
    )
    loss_dino = (
        dino_model(sr_01, hq_01)
        if dino_model is not None and float(tc.get("lambda_dino", 0.0)) > 0
        else sr_f.new_tensor(0.0)
    )

    t_idx = torch.randint(tc["noise_t_min"], tc["noise_t_max"], (B,), device=device)
    t, sigma = model.get_timestep_sigma_by_index(index=t_idx, batch_size=B, device=device, dtype=z_fake.dtype)
    noise = torch.randn_like(z_fake)
    n_fake, n_ref = model.predict_noise_pair(
        z_fake, z_hq, timesteps=t, sigma=sigma, noise=noise, text_embeds=te, text_mask=tm
    )
    n_fake_f = n_fake.float()
    n_ref_f = n_ref.float()
    eps = 1e-6
    fake_mean = n_fake_f.mean(dim=(2, 3))
    ref_mean = n_ref_f.mean(dim=(2, 3))
    fake_var = n_fake_f.var(dim=(2, 3), unbiased=False).clamp_min(eps)
    ref_var = n_ref_f.var(dim=(2, 3), unbiased=False).clamp_min(eps)
    loss_vsd = (
        0.5
        * (
            torch.log(ref_var / fake_var)
            + (fake_var + (fake_mean - ref_mean).pow(2)) / ref_var
            - 1.0
        )
    ).mean()

    use_timestep_weight = bool(tc.get("use_timestep_weight", True))
    if use_timestep_weight:
        nt = float(tc["num_train_timesteps"])
        t_weight = (math.log(nt + 1.0) - torch.log(t_idx.float() + 1.0)).mean()
        t_weight = t_weight / max(1e-6, math.log(nt + 1.0))
    else:
        t_weight = torch.tensor(1.0, device=device)

    loss = (
        float(tc.get("lambda_l2", 1.0)) * loss_l2
        + float(tc.get("lambda_lpips", 2.0)) * loss_lpips
        + float(tc.get("lambda_dino", 0.0)) * loss_dino
        + float(tc.get("lambda_vsd", 1.0)) * loss_vsd
    )
    return loss * t_weight, float(t_weight.item()), {
        "loss_l2": float(loss_l2.item()),
        "loss_lpips": float(loss_lpips.item()),
        "loss_dino": float(loss_dino.item()),
        "loss_vsd": float(loss_vsd.item()),
    }


def _mandatory_block_indices(n: int, keep_n: int, keep_first_last: bool) -> List[int]:
    keep_n = max(1, min(n, keep_n))
    mandatory = set()
    if keep_first_last and n >= 2:
        mandatory.add(0)
        mandatory.add(n - 1)
    if len(mandatory) > keep_n:
        mandatory = {0}
    return sorted(mandatory)


def _uniform_pick(candidates: List[int], remain: int) -> List[int]:
    if remain <= 0 or not candidates:
        return []
    if remain >= len(candidates):
        return list(candidates)
    if remain == 1:
        return [candidates[len(candidates) // 2]]

    picked = []
    for step in range(remain):
        pos = round(step * (len(candidates) - 1) / (remain - 1))
        picked.append(candidates[pos])

    deduped = []
    seen = set()
    for idx in picked:
        if idx not in seen:
            deduped.append(idx)
            seen.add(idx)
    for idx in candidates:
        if len(deduped) >= remain:
            break
        if idx not in seen:
            deduped.append(idx)
            seen.add(idx)
    return deduped


def choose_keep_indices_by_mode(
    n: int,
    keep_n: int,
    mode: str,
    keep_first_last: bool = True,
    block_scores: List[float] | None = None,
    random_seed: int = 123,
) -> List[int]:
    keep_n = max(1, min(n, keep_n))
    mandatory = set(_mandatory_block_indices(n, keep_n, keep_first_last))

    candidates = [i for i in range(n) if i not in mandatory]
    remain = keep_n - len(mandatory)

    if mode == "saliency":
        if block_scores is None:
            raise ValueError("block_scores are required when mode='saliency'")
        candidates.sort(key=lambda i: block_scores[i], reverse=True)
        picked_extra = candidates[: max(0, remain)]
    elif mode == "tail":
        picked_extra = sorted(candidates, reverse=True)[: max(0, remain)]
    elif mode == "uniform":
        picked_extra = _uniform_pick(candidates, remain)
    elif mode == "random":
        rng = random.Random(int(random_seed))
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        picked_extra = shuffled[: max(0, remain)]
    else:
        raise ValueError(f"Unsupported pruning selection mode: {mode}")

    picked = list(mandatory) + picked_extra
    if len(set(picked)) < keep_n:
        for idx in candidates:
            if idx not in picked:
                picked.append(idx)
            if len(set(picked)) >= keep_n:
                break
    return sorted(set(picked))


def choose_keep_indices(
    block_scores: List[float],
    keep_n: int,
    keep_first_last: bool = True,
) -> List[int]:
    return choose_keep_indices_by_mode(
        n=len(block_scores),
        keep_n=keep_n,
        mode="saliency",
        keep_first_last=keep_first_last,
        block_scores=block_scores,
    )
