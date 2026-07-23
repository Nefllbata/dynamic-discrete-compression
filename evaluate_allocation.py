"""Equal-budget spatial-allocation controls for CA-CFRVQ inference audits.

The helpers in this module deliberately operate on detached tensors.  They do
not call a model, mutate EMA statistics, or move a receiver's fine code to a
different spatial location.  :mod:`audit_pilot` owns model loading and result
serialization; keeping this layer pure makes its equal-budget contract easy to
test.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional

from compression.bitrate import adaptive_token_bitrate
from metrics.image_metrics import image_metrics


_GROUP_HEIGHT = 8
_GROUP_WIDTH = 8
_FINE_SCALE = 2


def topk_masks(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Select each receiver's largest ``counts[i]`` scores as a binary mask.

    Ties are resolved deterministically by row-major order, because PyTorch's
    stable sort preserves the flattened input order.  The output has NCHW shape
    ``[B, 1, H, W]`` and always contains precisely the requested cardinality.
    """
    normalised, flattened_counts = _validate_scores_and_counts(scores, counts)
    return _ranked_masks(normalised, flattened_counts, largest=True)


def bottomk_masks(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Select each receiver's smallest ``counts[i]`` scores as a binary mask."""
    normalised, flattened_counts = _validate_scores_and_counts(scores, counts)
    return _ranked_masks(normalised, flattened_counts, largest=False)


def random_masks(
    counts: torch.Tensor,
    *,
    seed: int,
    height: int = _GROUP_HEIGHT,
    width: int = _GROUP_WIDTH,
) -> torch.Tensor:
    """Return reproducible uniform random masks with receiver-local counts."""
    validated = _validate_counts(counts, height * width)
    if type(seed) is not int:
        raise ValueError("seed must be an int")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    mask = torch.zeros((validated.numel(), 1, height, width), dtype=torch.bool)
    for index, count in enumerate(validated.tolist()):
        if count:
            choices = torch.randperm(height * width, generator=generator)[:count]
            mask[index, 0].flatten()[choices] = True
    return mask


def shifted_masks(
    mask: torch.Tensor,
    *,
    shifts: Sequence[tuple[int, int]],
) -> dict[str, torch.Tensor]:
    """Produce deterministic circularly shifted alternatives for every image."""
    source = _validate_binary_group_mask(mask)
    output: dict[str, torch.Tensor] = {}
    for shift in shifts:
        if (
            not isinstance(shift, tuple)
            or len(shift) != 2
            or type(shift[0]) is not int
            or type(shift[1]) is not int
        ):
            raise ValueError("each shift must be an integer (row, column) tuple")
        key = f"shift_{shift[0]}_{shift[1]}"
        if key in output:
            raise ValueError(f"duplicate shift '{key}'")
        output[key] = torch.roll(source, shifts=shift, dims=(-2, -1))
    return output


def swapped_masks(
    mask: torch.Tensor,
    *,
    sample_ids: Sequence[str],
) -> tuple[torch.Tensor, dict[str, str]]:
    """Cyclically exchange masks among equal-count, distinct-ID donors.

    Each receiver is paired only with a donor having the same group count.  A
    singleton count bucket cannot satisfy that requirement and is rejected
    rather than quietly reusing the receiver's own mask.
    """
    source = _validate_binary_group_mask(mask)
    if len(sample_ids) != source.shape[0] or any(not isinstance(item, str) or not item for item in sample_ids):
        raise ValueError("sample_ids must contain one nonempty string per mask")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique")
    counts = source.flatten(start_dim=1).sum(dim=1).tolist()
    buckets: dict[int, list[int]] = {}
    for index, count in enumerate(counts):
        buckets.setdefault(int(count), []).append(index)
    result = torch.empty_like(source)
    donors: dict[str, str] = {}
    for indices in buckets.values():
        if len(indices) < 2:
            raise ValueError("cannot swap a mask whose selected-count bucket has only one image")
        ordered = sorted(indices, key=lambda value: sample_ids[value])
        for position, receiver in enumerate(ordered):
            donor = ordered[(position + 1) % len(ordered)]
            result[receiver] = source[donor]
            donors[sample_ids[receiver]] = sample_ids[donor]
    return result, donors


def residual_energy_scores(residual: torch.Tensor) -> torch.Tensor:
    """Return 8-by-8 mean absolute residual energy from 16-by-16 latents."""
    _validate_fine_tensor(residual, "residual")
    return functional.avg_pool2d(residual.detach().abs().mean(dim=1, keepdim=True), 2, 2)


def latent_gain_scores(residual: torch.Tensor, fine_quantized: torch.Tensor) -> torch.Tensor:
    """Return grouped detached latent gain ``||r||² - ||r-q||²``.

    The norm is summed across embedding channels at each fine location, then
    averaged over each corresponding 2-by-2 coarse group.  Ranking is
    unaffected by choosing a mean rather than a sum, and the mean is reported
    in the same per-fine-position units as selected/unselected summaries.
    """
    _validate_fine_tensor(residual, "residual")
    _validate_fine_tensor(fine_quantized, "fine_quantized")
    if residual.shape != fine_quantized.shape:
        raise ValueError("residual and fine_quantized must have the same shape")
    gain = residual.detach().square().sum(dim=1, keepdim=True) - (
        residual.detach() - fine_quantized.detach()
    ).square().sum(dim=1, keepdim=True)
    return functional.avg_pool2d(gain, 2, 2)


def masked_fine_indices(
    dense_indices: torch.LongTensor,
    group_mask: torch.Tensor,
) -> list[list[int]]:
    """Extract receiver-local fine IDs in the frozen TokenPacket order.

    The returned list never reorders IDs between fine positions: each selected
    coarse group appends its own row-major 2-by-2 dense cells.  It is used as a
    testable proof that alternate allocation controls retain the receiver's
    code at its selected location.
    """
    if not isinstance(dense_indices, torch.Tensor) or dense_indices.dtype != torch.long:
        raise ValueError("dense_indices must be a torch.long tensor")
    if dense_indices.ndim != 3 or dense_indices.shape[-2:] != (16, 16):
        raise ValueError("dense_indices must have shape [B, 16, 16]")
    mask = _validate_binary_group_mask(group_mask)
    if mask.shape[0] != dense_indices.shape[0] or mask.shape[-2:] != (8, 8):
        raise ValueError("group_mask must have shape [B, 1, 8, 8] matching dense_indices")
    extracted: list[list[int]] = []
    for image_indices, image_mask in zip(dense_indices.detach().cpu(), mask[:, 0].cpu(), strict=True):
        values: list[int] = []
        for row in range(8):
            for column in range(8):
                if bool(image_mask[row, column]):
                    values.extend(
                        int(value)
                        for value in image_indices[2 * row : 2 * row + 2, 2 * column : 2 * column + 2]
                        .reshape(-1)
                        .tolist()
                    )
        extracted.append(values)
    return extracted


def compose_selected_latent(
    base: torch.Tensor,
    fine_quantized: torch.Tensor,
    group_mask: torch.Tensor,
) -> torch.Tensor:
    """Compose ``base + mask * fine`` without changing any fine-code position."""
    _validate_fine_tensor(base, "base")
    _validate_fine_tensor(fine_quantized, "fine_quantized")
    if base.shape != fine_quantized.shape:
        raise ValueError("base and fine_quantized must have the same shape")
    mask = _validate_binary_group_mask(group_mask).to(device=base.device, dtype=base.dtype)
    if mask.shape[0] != base.shape[0] or mask.shape[-2:] != (8, 8):
        raise ValueError("group_mask must have shape [B, 1, 8, 8] matching base")
    expanded = mask.repeat_interleave(_FINE_SCALE, dim=-2).repeat_interleave(_FINE_SCALE, dim=-1)
    return base + expanded * fine_quantized


def paired_bootstrap_mean_difference(
    differences: np.ndarray | Sequence[float],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Return a reproducible percentile CI for a per-image paired difference."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("differences must be a nonempty one-dimensional finite array")
    if type(draws) is not int or draws <= 0:
        raise ValueError("draws must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")
    generator = np.random.default_rng(seed)
    samples = generator.integers(0, values.size, size=(draws, values.size))
    means = values[samples].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "draws": float(draws),
        "seed": float(seed),
    }


def classify_gate_allocation(
    *,
    random_difference: Mapping[str, float],
    bottom_difference: Mapping[str, float],
    selected_mean_latent_gain: float,
    unselected_mean_latent_gain: float,
    budget_match: bool,
) -> str:
    """Apply the frozen strong/weak/failed allocation evidence policy.

    ``difference`` is ``MSE_control - MSE_dynamic``; a positive number means
    dynamic allocation improved quality at the exact same token/bit budget.
    """
    if not budget_match:
        return "failed"
    random_mean, random_low = _difference_values(random_difference, "random_difference")
    bottom_mean, bottom_low = _difference_values(bottom_difference, "bottom_difference")
    if not math.isfinite(selected_mean_latent_gain) or not math.isfinite(unselected_mean_latent_gain):
        raise ValueError("latent-gain means must be finite")
    if random_mean <= 0.0 or bottom_mean <= 0.0:
        return "failed"
    if (
        random_low > 0.0
        and bottom_low > 0.0
        and selected_mean_latent_gain > unselected_mean_latent_gain
    ):
        return "strong"
    return "weak"


def run_allocation_controls(
    model: Any,
    loader: Iterable[Mapping[str, Any]],
    *,
    threshold: float,
    device: torch.device,
    output_dir: str | Path,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    """Evaluate content-aware allocation against exact-count alternatives.

    This inference-only routine calculates dense fine candidates once per
    receiver.  Every alternative reuses the receiver's fine vector at each
    selected spatial position, so neither code IDs nor embeddings migrate from
    a donor image or group.  Dynamic side information remains 64 bits for all
    controls; a donor-mask swap can be unavailable for a singleton ``M_i``
    bucket and is reported explicitly instead of being fabricated.
    """
    from models.adaptive_cfrvq import AdaptiveCFRVQ

    if not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("allocation controls require an AdaptiveCFRVQ model")
    target_threshold = _validate_probability(threshold, "threshold")
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        if any(destination.iterdir()):
            raise FileExistsError(f"allocation output directory already exists and is not empty: '{destination}'")
    else:
        destination.mkdir(parents=True, exist_ok=False)
    (destination / "success_cases").mkdir()
    (destination / "failure_cases").mkdir()

    prior_training = model.training
    records: list[dict[str, Any]] = []
    case_images: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    swap_pending: list[dict[str, Any]] = []
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                images, ids, paths = _batch_inputs(batch, device)
                z_f = model.encoder(images)
                z_c = model.coarse_head(z_f)
                coarse = model.coarse_quantizer(z_c)
                base = model.coarse_upsampler(coarse.quantized)
                residual = z_f - base.detach()
                gate_features = torch.cat(
                    (functional.avg_pool2d(z_f, 2, 2), functional.avg_pool2d(residual.abs(), 2, 2)),
                    dim=1,
                )
                _logits, probabilities = model.gate(gate_features)
                dynamic_mask = probabilities >= target_threshold
                candidate = model.fine_quantizer(residual, mask=None)
                fine_codes = candidate.quantized
                counts = dynamic_mask.flatten(start_dim=1).sum(dim=1).to(dtype=torch.long).cpu()
                controls: dict[str, torch.Tensor] = {
                    "dynamic_top": dynamic_mask.detach().cpu(),
                    "gate_bottom": bottomk_masks(probabilities.detach().cpu(), counts),
                    "residual_energy_top": topk_masks(residual_energy_scores(residual).cpu(), counts),
                    "latent_gain_top": topk_masks(latent_gain_scores(residual, fine_codes).cpu(), counts),
                }
                for seed in range(10):
                    controls[f"random_seed_{seed}"] = random_masks(counts, seed=seed)
                for name, shifted in shifted_masks(
                    dynamic_mask.detach().cpu(), shifts=((0, 1), (1, 0), (1, 1), (2, 2), (4, 4))
                ).items():
                    controls[name] = shifted
                group_residual = residual_energy_scores(residual).detach().cpu()
                group_gain = latent_gain_scores(residual, fine_codes).detach().cpu()
                coarse_error = functional.avg_pool2d(
                    (model.decoder(base) - images).detach().abs().mean(dim=1, keepdim=True), 16, 16
                ).cpu()

                reconstructions: dict[str, torch.Tensor] = {}
                for control_name, mask_cpu in controls.items():
                    payloads = masked_fine_indices(candidate.indices.detach().cpu(), mask_cpu)
                    if any(len(payload) != 4 * int(mask.sum().item()) for payload, mask in zip(payloads, mask_cpu[:, 0], strict=True)):
                        raise RuntimeError("allocation control did not retain receiver-local fine IDs")
                    local_mask = mask_cpu.to(device=device, dtype=base.dtype)
                    reconstruction = model.decoder(compose_selected_latent(base, fine_codes, local_mask))
                    reconstructions[control_name] = reconstruction
                    _append_control_records(
                        records=records,
                        control=control_name,
                        sample_ids=ids,
                        paths=paths,
                        reconstruction=reconstruction,
                        target=images,
                        group_mask=mask_cpu,
                        residual_scores=group_residual,
                        gain_scores=group_gain,
                        coarse_error_scores=coarse_error,
                        kc=model.coarse_codebook_size,
                        kf=model.fine_codebook_size,
                    )
                random_zero = reconstructions["random_seed_0"]
                for index, sample_id in enumerate(ids):
                    case_images[sample_id] = (
                        images[index].detach().cpu(),
                        reconstructions["dynamic_top"][index].detach().cpu(),
                        random_zero[index].detach().cpu(),
                    )
                swap_pending.extend(
                    _swap_entries(
                        ids=ids,
                        paths=paths,
                        images=images.detach().cpu(),
                        base=base.detach().cpu(),
                        fine_codes=fine_codes.detach().cpu(),
                        counts=counts,
                        dynamic_masks=dynamic_mask.detach().cpu(),
                        residual_scores=group_residual,
                        gain_scores=group_gain,
                        coarse_error_scores=coarse_error,
                    )
                )
            _evaluate_swapped_entries(
                model=model,
                entries=swap_pending,
                device=device,
                records=records,
            )
    finally:
        model.train(prior_training)

    _validate_record_budget(records)
    paths = _write_allocation_artifacts(
        destination=destination,
        records=records,
        case_images=case_images,
        bootstrap_draws=bootstrap_draws,
    )
    return paths


def _ranked_masks(scores: torch.Tensor, counts: torch.Tensor, *, largest: bool) -> torch.Tensor:
    batch, _channel, height, width = scores.shape
    flat_scores = scores.detach().reshape(batch, height * width)
    ordering = torch.argsort(flat_scores, dim=1, descending=largest, stable=True)
    result = torch.zeros_like(flat_scores, dtype=torch.bool)
    for row, count in enumerate(counts.tolist()):
        if count:
            result[row, ordering[row, :count]] = True
    return result.reshape(batch, 1, height, width)


def _validate_scores_and_counts(scores: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(scores, torch.Tensor) or scores.ndim != 4 or scores.shape[1] != 1:
        raise ValueError("scores must have shape [B, 1, H, W]")
    if not scores.is_floating_point() or not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must be finite floating point values")
    return scores, _validate_counts(counts, scores.shape[-2] * scores.shape[-1], batch_size=scores.shape[0])


def _validate_counts(counts: torch.Tensor, maximum: int, *, batch_size: int | None = None) -> torch.Tensor:
    if not isinstance(counts, torch.Tensor) or counts.ndim != 1:
        raise ValueError("counts must be a one-dimensional tensor")
    if counts.dtype == torch.bool or counts.is_complex():
        raise ValueError("counts must be integer values")
    numeric = counts.detach().to(device="cpu")
    if numeric.is_floating_point() and (not bool(torch.isfinite(numeric).all()) or not bool((numeric == numeric.round()).all())):
        raise ValueError("counts must be finite integer values")
    values = numeric.to(dtype=torch.long)
    if values.numel() == 0 or bool((values < 0).any()) or bool((values > maximum).any()):
        raise ValueError(f"counts must lie in [0, {maximum}]")
    if batch_size is not None and values.numel() != batch_size:
        raise ValueError("counts must have one value per score image")
    return values


def _validate_binary_group_mask(mask: torch.Tensor) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("group_mask must have shape [B, 1, H, W]")
    if not bool(torch.logical_or(mask == 0, mask == 1).all()):
        raise ValueError("group_mask must be binary")
    return mask.detach().to(dtype=torch.bool)


def _validate_fine_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[-2:] != (16, 16):
        raise ValueError(f"{name} must have NCHW shape [B, D, 16, 16]")
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain finite floating-point values")


def _difference_values(value: Mapping[str, float], name: str) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    mean = value.get("mean")
    low = value.get("ci_low")
    if not isinstance(mean, (int, float)) or not isinstance(low, (int, float)):
        raise ValueError(f"{name} must contain numeric mean and ci_low")
    return float(mean), float(low)


def _validate_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return float(value)


def _batch_inputs(batch: Mapping[str, Any], device: torch.device) -> tuple[torch.Tensor, list[str], list[str]]:
    images = batch.get("image")
    ids = batch.get("id")
    paths = batch.get("path")
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
        raise ValueError("allocation loader batches require nonempty NCHW image tensors")
    if (
        isinstance(ids, (str, bytes))
        or not isinstance(ids, Sequence)
        or isinstance(paths, (str, bytes))
        or not isinstance(paths, Sequence)
        or len(ids) != images.shape[0]
        or len(paths) != images.shape[0]
        or any(not isinstance(value, str) or not value for value in ids)
        or any(not isinstance(value, str) or not value for value in paths)
    ):
        raise ValueError("allocation loader batches require one nonempty id and path per image")
    return images.to(device=device, dtype=torch.float32), list(ids), list(paths)


def _append_control_records(
    *,
    records: list[dict[str, Any]],
    control: str,
    sample_ids: Sequence[str],
    paths: Sequence[str],
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    group_mask: torch.Tensor,
    residual_scores: torch.Tensor,
    gain_scores: torch.Tensor,
    coarse_error_scores: torch.Tensor,
    kc: int,
    kf: int,
) -> None:
    metrics = image_metrics(reconstruction, target)
    for index, sample_id in enumerate(sample_ids):
        mask = group_mask[index, 0].to(dtype=torch.bool)
        groups = int(mask.sum().item())
        cost = adaptive_token_bitrate(64 + 4 * groups, kc, kf, mask_bits=64)
        record = {
            "id": sample_id,
            "path": paths[index],
            "control": control,
            "selected_groups": groups,
            "token_count": cost.token_count,
            "token_bits": cost.token_bits,
            "mask_bits": cost.mask_bits,
            "core_bits": cost.core_bits,
            "core_bpp": cost.bpp,
            "mse": float(metrics.mse[index].item()),
            "psnr": float(metrics.psnr[index].item()),
            "ssim": float(metrics.ssim[index].item()),
        }
        record.update(_selected_unselected_values(mask, residual_scores[index, 0], "residual"))
        record.update(_selected_unselected_values(mask, gain_scores[index, 0], "latent_gain"))
        record.update(_selected_unselected_values(mask, coarse_error_scores[index, 0], "coarse_error"))
        records.append(record)


def _selected_unselected_values(mask: torch.Tensor, values: torch.Tensor, prefix: str) -> dict[str, float]:
    selected = values[mask]
    unselected = values[~mask]
    return {
        f"selected_mean_{prefix}": float(selected.float().mean().item()) if selected.numel() else math.nan,
        f"unselected_mean_{prefix}": float(unselected.float().mean().item()) if unselected.numel() else math.nan,
    }


def _swap_entries(
    *,
    ids: Sequence[str],
    paths: Sequence[str],
    images: torch.Tensor,
    base: torch.Tensor,
    fine_codes: torch.Tensor,
    counts: torch.Tensor,
    dynamic_masks: torch.Tensor,
    residual_scores: torch.Tensor,
    gain_scores: torch.Tensor,
    coarse_error_scores: torch.Tensor,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index, sample_id in enumerate(ids):
        entries.append(
            {
                "id": sample_id,
                "path": paths[index],
                "image": images[index : index + 1],
                "base": base[index : index + 1],
                "fine_codes": fine_codes[index : index + 1],
                "count": int(counts[index].item()),
                "dynamic_mask": dynamic_masks[index : index + 1].to(dtype=torch.bool),
                "residual_scores": residual_scores[index : index + 1],
                "gain_scores": gain_scores[index : index + 1],
                "coarse_error_scores": coarse_error_scores[index : index + 1],
            }
        )
    return entries


def _evaluate_swapped_entries(
    *,
    model: Any,
    entries: list[dict[str, Any]],
    device: torch.device,
    records: list[dict[str, Any]],
) -> None:
    buckets: dict[int, list[int]] = {}
    for index, entry in enumerate(entries):
        buckets.setdefault(int(entry["count"]), []).append(index)
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        ordered = sorted(bucket, key=lambda index: str(entries[index]["id"]))
        for position, receiver_index in enumerate(ordered):
            donor_index = ordered[(position + 1) % len(ordered)]
            paired.append((entries[receiver_index], entries[donor_index]))
    for start in range(0, len(paired), 16):
        chunk = paired[start : start + 16]
        base = torch.cat([entry[0]["base"] for entry in chunk], dim=0).to(device=device)
        fine_codes = torch.cat([entry[0]["fine_codes"] for entry in chunk], dim=0).to(device=device)
        targets = torch.cat([entry[0]["image"] for entry in chunk], dim=0).to(device=device)
        masks = torch.cat([entry[1]["dynamic_mask"] for entry in chunk], dim=0)
        reconstruction = model.decoder(compose_selected_latent(base, fine_codes, masks.to(device=device, dtype=base.dtype)))
        _append_control_records(
            records=records,
            control="swapped",
            sample_ids=[str(receiver["id"]) for receiver, _donor in chunk],
            paths=[str(receiver["path"]) for receiver, _donor in chunk],
            reconstruction=reconstruction,
            target=targets,
            group_mask=masks,
            residual_scores=torch.cat([receiver["residual_scores"] for receiver, _donor in chunk], dim=0),
            gain_scores=torch.cat([receiver["gain_scores"] for receiver, _donor in chunk], dim=0),
            coarse_error_scores=torch.cat([receiver["coarse_error_scores"] for receiver, _donor in chunk], dim=0),
            kc=model.coarse_codebook_size,
            kf=model.fine_codebook_size,
        )
        first_record = len(records) - len(chunk)
        for index, (_receiver, donor) in enumerate(chunk):
            records[first_record + index]["donor_id"] = str(donor["id"])


def _validate_record_budget(records: Sequence[Mapping[str, Any]]) -> None:
    by_id: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        sample_id = record.get("id")
        control = record.get("control")
        if not isinstance(sample_id, str) or not isinstance(control, str):
            raise RuntimeError("allocation records require string id and control")
        if control in by_id.setdefault(sample_id, {}):
            raise RuntimeError(f"duplicate allocation record for id={sample_id!r}, control={control!r}")
        by_id[sample_id][control] = record
    for sample_id, control_rows in by_id.items():
        dynamic = control_rows.get("dynamic_top")
        if dynamic is None:
            raise RuntimeError(f"allocation records are missing dynamic_top for id '{sample_id}'")
        for control, row in control_rows.items():
            if control == "dynamic_top":
                continue
            if row["token_count"] != dynamic["token_count"] or row["core_bits"] != dynamic["core_bits"]:
                raise RuntimeError(f"allocation control '{control}' changed token/core-bit budget for id '{sample_id}'")
            donor = row.get("donor_id")
            if control == "swapped" and (not isinstance(donor, str) or donor == sample_id):
                raise RuntimeError(f"swapped allocation used an invalid donor for id '{sample_id}'")


def _write_allocation_artifacts(
    *,
    destination: Path,
    records: list[dict[str, Any]],
    case_images: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    bootstrap_draws: int,
) -> dict[str, Any]:
    if not records:
        raise ValueError("allocation audit received no images")
    dynamic_rows = {str(row["id"]): row for row in records if row["control"] == "dynamic_top"}
    by_control: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        control = str(row["control"])
        dynamic = dynamic_rows[str(row["id"])]
        row["mse_difference_vs_dynamic"] = float(row["mse"]) - float(dynamic["mse"])
        row["psnr_difference_vs_dynamic"] = float(row["psnr"]) - float(dynamic["psnr"])
        row["ssim_difference_vs_dynamic"] = float(row["ssim"]) - float(dynamic["ssim"])
        by_control.setdefault(control, []).append(row)

    per_image_path = destination / "per_image.csv"
    fields = tuple(sorted({key for row in records for key in row}))
    with per_image_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: (str(row["control"]), str(row["id"]))))

    dynamic_ids = sorted(dynamic_rows)
    control_summaries: dict[str, Any] = {}
    paired_rows: list[dict[str, Any]] = []
    for control, rows in sorted(by_control.items()):
        row_by_id = {str(row["id"]): row for row in rows}
        if control != "dynamic_top":
            ids = sorted(row_by_id)
            differences = np.asarray([float(row_by_id[item]["mse_difference_vs_dynamic"]) for item in ids], dtype=np.float64)
            for item in ids:
                row = row_by_id[item]
                paired_rows.append(
                    {
                        "id": item,
                        "control": control,
                        "mse_control_minus_dynamic": row["mse_difference_vs_dynamic"],
                        "psnr_control_minus_dynamic": row["psnr_difference_vs_dynamic"],
                        "ssim_control_minus_dynamic": row["ssim_difference_vs_dynamic"],
                        "dynamic_better_mse": int(float(row["mse_difference_vs_dynamic"]) > 0.0),
                    }
                )
            bootstrap = paired_bootstrap_mean_difference(differences, draws=bootstrap_draws, seed=0)
        else:
            ids = sorted(row_by_id)
            bootstrap = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "draws": 0.0, "seed": 0.0}
        control_summaries[control] = {
            "image_count": len(rows),
            "mse_mean": _mean_field(rows, "mse"),
            "psnr_mean": _mean_field(rows, "psnr"),
            "ssim_mean": _mean_field(rows, "ssim"),
            "dynamic_better_fraction": _mean_field(rows, "mse_difference_vs_dynamic", predicate=lambda value: value > 0.0),
            "paired_mse_control_minus_dynamic": bootstrap,
            "token_count_match": all(int(row["token_count"]) == int(dynamic_rows[str(row["id"])]["token_count"]) for row in rows),
            "core_bits_match": all(int(row["core_bits"]) == int(dynamic_rows[str(row["id"])]["core_bits"]) for row in rows),
            "selected_mean_residual": _mean_field(rows, "selected_mean_residual"),
            "unselected_mean_residual": _mean_field(rows, "unselected_mean_residual"),
            "selected_mean_latent_gain": _mean_field(rows, "selected_mean_latent_gain"),
            "unselected_mean_latent_gain": _mean_field(rows, "unselected_mean_latent_gain"),
            "selected_mean_coarse_error": _mean_field(rows, "selected_mean_coarse_error"),
            "unselected_mean_coarse_error": _mean_field(rows, "unselected_mean_coarse_error"),
        }

    random_controls = [name for name in by_control if name.startswith("random_seed_")]
    random_seed_rows: list[dict[str, Any]] = []
    random_average_difference: list[float] = []
    for sample_id in dynamic_ids:
        values = [float({str(row["id"]): row for row in by_control[name]}[sample_id]["mse"]) for name in random_controls]
        random_average_difference.append(float(np.mean(values)) - float(dynamic_rows[sample_id]["mse"]))
    random_bootstrap = paired_bootstrap_mean_difference(np.asarray(random_average_difference), draws=bootstrap_draws, seed=0)
    for name in sorted(random_controls):
        summary = control_summaries[name]
        random_seed_rows.append(
            {
                "control": name,
                "mse_mean": summary["mse_mean"],
                "psnr_mean": summary["psnr_mean"],
                "ssim_mean": summary["ssim_mean"],
                "mse_control_minus_dynamic": summary["paired_mse_control_minus_dynamic"]["mean"],
            }
        )
    bottom = control_summaries["gate_bottom"]["paired_mse_control_minus_dynamic"]
    dynamic_summary = control_summaries["dynamic_top"]
    status = classify_gate_allocation(
        random_difference=random_bootstrap,
        bottom_difference=bottom,
        selected_mean_latent_gain=float(dynamic_summary["selected_mean_latent_gain"]),
        unselected_mean_latent_gain=float(dynamic_summary["unselected_mean_latent_gain"]),
        budget_match=all(
            bool(summary["token_count_match"]) and bool(summary["core_bits_match"])
            for name, summary in control_summaries.items()
            if name != "dynamic_top"
        ),
    )
    summary = {
        "allocation_status": status,
        "random_advantage": random_bootstrap,
        "bottom_advantage": bottom,
        "controls": control_summaries,
        "dynamic_selected_vs_unselected": {
            "latent_gain": {
                "selected": dynamic_summary["selected_mean_latent_gain"],
                "unselected": dynamic_summary["unselected_mean_latent_gain"],
            },
            "residual": {
                "selected": dynamic_summary["selected_mean_residual"],
                "unselected": dynamic_summary["unselected_mean_residual"],
            },
            "coarse_error": {
                "selected": dynamic_summary["selected_mean_coarse_error"],
                "unselected": dynamic_summary["unselected_mean_coarse_error"],
            },
        },
        "swapped_excluded_singleton_count": len(dynamic_ids) - len(by_control.get("swapped", [])),
        "bootstrap_draws": bootstrap_draws,
    }
    summary_path = destination / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paired_path = destination / "paired_differences.csv"
    with paired_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "control", "mse_control_minus_dynamic", "psnr_control_minus_dynamic", "ssim_control_minus_dynamic", "dynamic_better_mse"))
        writer.writeheader()
        writer.writerows(sorted(paired_rows, key=lambda row: (row["control"], row["id"])))
    random_path = destination / "random_seed_summary.csv"
    with random_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("control", "mse_mean", "psnr_mean", "ssim_mean", "mse_control_minus_dynamic"))
        writer.writeheader()
        writer.writerows(random_seed_rows)
    _save_cases(destination, dynamic_rows, by_control.get("random_seed_0", []), case_images)
    return {
        "per_image_csv": str(per_image_path),
        "summary_json": str(summary_path),
        "paired_differences_csv": str(paired_path),
        "random_seed_summary_csv": str(random_path),
        "allocation_status": status,
        "summary": summary,
    }


def _mean_field(rows: Sequence[Mapping[str, Any]], field: str, predicate: Any | None = None) -> float:
    values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
    if predicate is not None:
        return float(np.mean([bool(predicate(value)) for value in values]))
    return float(np.nanmean(values))


def _save_cases(
    destination: Path,
    dynamic_rows: Mapping[str, Mapping[str, Any]],
    random_rows: Sequence[Mapping[str, Any]],
    case_images: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    from torchvision.utils import save_image

    random_by_id = {str(row["id"]): row for row in random_rows}
    differences = [
        (float(random_by_id[item]["mse"]) - float(dynamic_rows[item]["mse"]), item)
        for item in sorted(dynamic_rows)
        if item in random_by_id and item in case_images
    ]
    for directory_name, selected in (
        ("success_cases", sorted(differences, reverse=True)[:8]),
        ("failure_cases", sorted(differences)[:8]),
    ):
        for _difference, sample_id in selected:
            original, dynamic, random = case_images[sample_id]
            save_image(torch.cat((original, dynamic, random), dim=-1), destination / directory_name / f"{sample_id}.png")


__all__ = [
    "bottomk_masks",
    "classify_gate_allocation",
    "compose_selected_latent",
    "latent_gain_scores",
    "masked_fine_indices",
    "paired_bootstrap_mean_difference",
    "random_masks",
    "residual_energy_scores",
    "run_allocation_controls",
    "shifted_masks",
    "swapped_masks",
    "topk_masks",
]
