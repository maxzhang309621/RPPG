"""160 帧窗口上训练 RGB 旋转主干，并在 10 秒段上算心率。

两次运行用同一套步数、同一划分、同一个随机种子。第二次只改一个模块，
由 --variant 选择。近红外不进入模型。
"""

import argparse
import csv
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import hr
from data import CACHE_ROOT, load_cached_video, load_manifest, WindowDataset
from loss import hop_loss
from model import RGBRotation


SRC = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(SRC, "records")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(variant):
    if variant == "draft":
        return RGBRotation()
    if variant == "bounded-correction":
        return RGBRotation(correction_limit=1.0)
    raise SystemExit(f"还没有这个变体: {variant}")


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_video(model, row, device):
    frames, background, face, pulse = load_cached_video(row)
    with torch.inference_mode():
        output = model(
        torch.from_numpy(np.ascontiguousarray(frames)).unsqueeze(0).to(device),
        torch.from_numpy(np.ascontiguousarray(background)).unsqueeze(0).to(device),
        torch.from_numpy(np.ascontiguousarray(face)).unsqueeze(0).to(device),
            store_attention=False,
        )
        wave = output["wave"][0].detach().cpu().numpy()
        state_norm = output["state"][0].detach().norm(dim=-1).cpu().numpy()
        diagnostic = {
            "alpha": float(output["alpha"].mean()),
            "correction": float(output["correction"].detach().norm(dim=-1).mean()),
            "state": float(state_norm.mean()),
            "clip_rate": float(output["clip_hits"] / max(output["frequency_count"], 1)),
            "raw_abs": float(output["raw_abs"] / max(output["frequency_count"], 1)),
            "omega_std": float(output["omega"][0].std()),
            "face_rate": float(np.mean(face)),
            "activity_gt1": float((output["activity"] > 1).float().mean()),
        }
    if state_norm.size > 332:
        diagnostic["state_early"] = float(state_norm[32:332].mean())
    if state_norm.size > 900:
        diagnostic["state_late"] = float(state_norm[600:900].mean())
    segments = []
    for prediction, label, start in hr.segment_pairs(wave, pulse):
        segments.append(
            {
                "dataset": row["dataset"],
                "split": row["split"],
                "subject": int(row["subject"]),
                "key": row["key"],
                "start": int(start),
                "pred_hr": hr.heart_rate_bpm(prediction),
                "label_hr": hr.heart_rate_bpm(label),
                "wave_pearson": hr.waveform_correlation(prediction, label),
            }
        )
    return segments, diagnostic


def _mean(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not values:
        return None
    return float(np.mean(values))


def evaluate(model, rows, device):
    model.eval()
    grouped = {}
    diagnostics = []
    for index, row in enumerate(rows):
        segments, diagnostic = run_video(model, row, device)
        diagnostic["dataset"] = row["dataset"]
        diagnostic["split"] = row["split"]
        diagnostics.append(diagnostic)
        for segment in segments:
            grouped.setdefault((segment["split"], segment["dataset"]), []).append(segment)
            grouped.setdefault((segment["split"], "ALL"), []).append(segment)
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"eval {index + 1}/{len(rows)}", flush=True)
    summary = {}
    for (split, dataset), segments in sorted(grouped.items()):
        packed = hr.summarize(
            [segment["pred_hr"] for segment in segments],
            [segment["label_hr"] for segment in segments],
        )
        packed["wave_pearson"] = _mean([segment["wave_pearson"] for segment in segments])
        summary.setdefault(split, {})[dataset] = packed
    train_labels = [segment["label_hr"] for segment in grouped.get(("train", "ALL"), [])]
    train_labels = [value for value in train_labels if np.isfinite(value)]
    reference = float(np.median(train_labels)) if train_labels else None
    baseline = {}
    if reference is not None:
        for split in ("train", "holdout"):
            labels = [segment["label_hr"] for segment in grouped.get((split, "ALL"), [])]
            baseline[split] = hr.summarize(np.full(len(labels), reference), labels)
    diagnostic_mean = {}
    for split in ("train", "holdout"):
        chosen = [item for item in diagnostics if item["split"] == split]
        diagnostic_mean[split] = {
            key: _mean([item.get(key) for item in chosen])
            for key in ("alpha", "correction", "state", "clip_rate", "raw_abs", "omega_std", "face_rate", "activity_gt1", "state_early", "state_late")
        }
    segments = []
    for (_split, dataset), items in grouped.items():
        if dataset == "ALL":
            continue
        segments.extend(items)
    return summary, baseline, diagnostic_mean, segments


def save_segments(path, segments):
    fields = ["dataset", "split", "subject", "key", "start", "pred_hr", "label_hr", "wave_pearson"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for segment in segments:
            writer.writerow({key: segment[key] for key in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="draft")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=["PURE", "UBFC", "MMPD"])
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        raise SystemExit("steps 和 batch-size 必须是正整数")
    set_seed(args.seed)
    manifest = load_manifest()
    wanted = {item.upper() for item in args.datasets}
    rows = [row for row in manifest["rows"] if row["dataset"] in wanted]
    present = {row["dataset"] for row in rows}
    missing = sorted(wanted - present)
    if missing:
        raise SystemExit(f"清单里没有这些数据: {missing}。缓存目录 {CACHE_ROOT}")
    train_rows = [row for row in rows if row["split"] == "train"]
    hold_rows = [row for row in rows if row["split"] == "holdout"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    dataset = WindowDataset(train_rows)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= args.batch_size,
        generator=generator,
    )
    model = build_model(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"variant={args.variant} device={device} params={parameters} "
        f"train_videos={len(train_rows)} holdout_videos={len(hold_rows)} "
        f"windows={len(dataset)} batch={args.batch_size} steps={args.steps} lr={args.lr}",
        flush=True,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    cursor = iter(loader)
    began = time.time()
    loss_rows = []
    while step < args.steps:
        try:
            batch = next(cursor)
        except StopIteration:
            cursor = iter(loader)
            batch = next(cursor)
        frames, background, face, pulse = [item.to(device, non_blocking=True) for item in batch]
        output = model(frames, background, face, store_attention=True)
        loss, parts = hop_loss(output, pulse, face)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss 不是有限数: {float(loss)} parts={parts}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        row = {"step": step, "loss": float(loss.detach()), "seconds": time.time() - began}
        row.update({key: parts[key] for key in ("pulse", "hold", "dark", "attn")})
        loss_rows.append(row)
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"step {step}/{args.steps} loss={row['loss']:.4f} pulse={row['pulse']:.4f} "
                f"hold={row['hold']:.4f} dark={row['dark']:.4f} attn={row['attn']:.4f} "
                f"elapsed_min={(time.time() - began) / 60:.2f}",
                flush=True,
            )
    train_minutes = (time.time() - began) / 60.0
    os.makedirs(RECORDS, exist_ok=True)
    out_dir = os.path.join(SRC, "outputs", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"model": model.state_dict(), "variant": args.variant, "steps": args.steps}, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(RECORDS, f"{args.tag}_loss.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(loss_rows[0].keys()))
        writer.writeheader()
        writer.writerows(loss_rows)
    summary = {
        "tag": args.tag,
        "variant": args.variant,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "parameters": parameters,
        "train_minutes": train_minutes,
        "device": str(device),
        "git": git_hash(),
        "train_videos": len(train_rows),
        "holdout_videos": len(hold_rows),
        "windows": len(dataset),
        "holdout_subjects": manifest.get("holdout_subjects"),
        "final_loss": loss_rows[-1],
    }
    if not args.skip_eval:
        eval_began = time.time()
        metrics, baseline, diagnostics, segments = evaluate(model, rows, device)
        summary["eval_minutes"] = (time.time() - eval_began) / 60.0
        summary["hr"] = metrics
        summary["constant_hr_baseline"] = baseline
        summary["diagnostics"] = diagnostics
        save_segments(os.path.join(RECORDS, f"{args.tag}_segments.csv"), segments)
        print(json.dumps({"hr": metrics, "baseline": baseline, "diagnostics": diagnostics}, ensure_ascii=False, indent=2), flush=True)
    with open(os.path.join(RECORDS, f"{args.tag}.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"wrote {os.path.join(RECORDS, args.tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
