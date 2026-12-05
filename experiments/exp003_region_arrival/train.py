"""初版入口：两条区域波形、背景谱否决、时间差，以及一个共享拟合。

没有面部视频和接触式脉搏时只写数据清单，不编造时间差。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import inventory, load_clip, split_clips, usable_records
from fit import fit_green_weights, fit_shared_fir
from rois import region_rgb
from selfcheck import run_self_check
from signals import delays_agree, measure_projection, rotation_decision


def load_config(path):
    cfg = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if value in {"true", "false"}:
                cfg[key.strip()] = value == "true"
            else:
                try:
                    cfg[key.strip()] = int(value) if value.isdigit() else float(value)
                except ValueError:
                    cfg[key.strip()] = value
    return cfg


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summarize_inventory(records):
    counts = Counter(item["kind"] for item in records)
    groups = {}
    for item in records:
        if item["kind"] != "geometry_only":
            continue
        parent = str(Path(item["path"]).parent)
        bucket = groups.setdefault(parent, {"count": 0, "frames_min": None, "frames_max": None, "keys": item.get("keys")})
        bucket["count"] += 1
        shape = item.get("shapes", {}).get("landmarks")
        if shape:
            length = int(shape[0])
            bucket["frames_min"] = length if bucket["frames_min"] is None else min(bucket["frames_min"], length)
            bucket["frames_max"] = length if bucket["frames_max"] is None else max(bucket["frames_max"], length)
    examples = []
    for item in records:
        if item["kind"] == "geometry_only":
            continue
        examples.append({key: item[key] for key in item if key != "shapes"})
    return {"counts": dict(counts), "geometry_caches": groups, "other": examples}


def _windows(count, fs, win_sec, step_sec):
    win = int(round(float(win_sec) * fs))
    step = max(1, int(round(float(step_sec) * fs)))
    if count < win:
        if count >= int(4 * fs):
            yield 0, count
        return
    start = 0
    while start + win <= count:
        yield start, start + win
        start += step


def _prepare_clip(clip):
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(clip["frames"], clip["landmarks"])
    return {
        **{key: clip[key] for key in ("clip_id", "subject", "path", "fs", "rotation_deg", "pair_key")},
        "rgb_f": rgb_f,
        "rgb_c": rgb_c,
        "rgb_b": rgb_b,
        "bvp": clip["bvp"],
        "background_fraction": fraction,
    }


def _measure_span(sample, mode, cfg):
    fs = float(sample["fs"])
    results = []
    for start, end in _windows(len(sample["bvp"]), fs, cfg["window_sec"], cfg["step_sec"]):
        measured = measure_projection(
            sample["rgb_f"][start:end],
            sample["rgb_c"][start:end],
            sample["rgb_b"][start:end],
            sample["bvp"][start:end],
            fs,
            mode,
            cfg,
            sample["background_fraction"],
        )
        measured["clip_id"] = sample["clip_id"]
        measured["start"] = start
        results.append(measured)
    return results


def _median(values):
    values = [float(item) for item in values if item is not None]
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _pack(results):
    accepted = [item for item in results if item["accepted"]]
    delays = [item["delay_ms"] for item in accepted]
    rates = [item["frequency_hz"] for item in accepted if item["frequency_hz"] is not None]
    reasons = Counter(item["reason"] for item in results)
    return {
        "n_windows": len(results),
        "n_accepted": len(accepted),
        "delay_ms": _median(delays),
        "delay_std_across_windows_ms": None
        if len(delays) < 2
        else float(np.std(np.asarray(delays, dtype=np.float64), ddof=1)),
        "side_rate_bpm": None if not rates else float(np.median(rates) * 60.0),
        "reasons": dict(reasons),
    }


def _fit_samples(samples, cfg):
    pieces = []
    for sample in samples:
        fs = float(sample["fs"])
        for start, end in _windows(len(sample["bvp"]), fs, cfg["window_sec"], cfg["step_sec"]):
            pieces.append(
                (
                    sample["rgb_f"][start:end],
                    sample["rgb_c"][start:end],
                    sample["bvp"][start:end],
                    fs,
                )
            )
    return pieces


def _temporal_split(sample, frac=0.7):
    cut = int(len(sample["bvp"]) * frac)
    cut = max(cut, int(4 * sample["fs"]))
    cut = min(cut, len(sample["bvp"]) - int(4 * sample["fs"]))

    def take(start, end):
        return {
            **sample,
            "rgb_f": sample["rgb_f"][start:end],
            "rgb_c": sample["rgb_c"][start:end],
            "rgb_b": sample["rgb_b"][start:end],
            "bvp": sample["bvp"][start:end],
            "clip_id": sample["clip_id"] + ("_train" if start == 0 else "_test"),
        }

    if cut <= 0 or cut >= len(sample["bvp"]):
        return [sample], [sample]
    return [take(0, cut)], [take(cut, len(sample["bvp"]))]


def run_dataset(clips, cfg):
    prepared = [_prepare_clip(clip) for clip in clips]
    train, test = split_clips(prepared, int(cfg["seed"]))
    split = "subject"
    if not test:
        split = "time"
        train, test = [], []
        for sample in prepared:
            train_part, test_part = _temporal_split(sample)
            train.extend(train_part)
            test.extend(test_part)
    pieces = _fit_samples(train, cfg)
    band = (cfg["band_lo"], cfg["band_hi"])
    weights, loss_before, loss_after = fit_green_weights(
        pieces, steps=int(cfg["fit_steps"]), lr=float(cfg["fit_lr"]), band=band
    )
    fir_report = []
    for sample in train[:3]:
        coeff, before, after, _, _ = fit_shared_fir(
            sample["rgb_f"],
            sample["rgb_c"],
            sample["bvp"],
            sample["fs"],
            weights,
            taps=int(cfg["fir_taps"]),
            band=band,
        )
        fir_report.append(
            {
                "clip_id": sample["clip_id"],
                "pearson_before": before,
                "pearson_after": after,
                "taps": [round(float(item), 4) for item in coeff],
            }
        )
    pos_results, luma_results, fit_results = [], [], []
    for sample in test:
        pos_results.extend(_measure_span(sample, "pos", cfg))
        luma_results.extend(_measure_span(sample, "luma", cfg))
        fit_results.extend(_measure_span(sample, weights, cfg))
    pos_pack, luma_pack = _pack(pos_results), _pack(luma_results)
    fit_pack = _pack(fit_results)
    rotation = _rotation_report(test, cfg)
    kept = delays_agree(pos_pack["delay_ms"], luma_pack["delay_ms"], cfg["agree_ms"])
    return {
        "split": split,
        "n_train_clips": len(train),
        "n_test_clips": len(test),
        "weights": [round(float(item), 4) for item in weights],
        "fit_loss_before": loss_before,
        "fit_loss_after": loss_after,
        "fir": fir_report,
        "green_combo_pos": pos_pack,
        "luminance": luma_pack,
        "green_combo_fit": fit_pack,
        "pos_and_luma_agree": kept,
        "rotation_control": rotation,
        "contact_compared": pos_pack["n_accepted"] > 0 or luma_pack["n_accepted"] > 0,
    }


def _rotation_report(samples, cfg):
    enabled = bool(cfg["rotation_control"])
    groups = {}
    for sample in samples:
        groups.setdefault(sample["pair_key"], []).append(sample)
    decisions = []
    saw_pair = False
    for key, group in groups.items():
        by_angle = {}
        for sample in group:
            if sample["rotation_deg"] in (0, 90):
                by_angle.setdefault(sample["rotation_deg"], []).append(sample)
        if 0 in by_angle and 90 in by_angle:
            saw_pair = True
        upright = _median_delay(by_angle.get(0, []), cfg) if 0 in by_angle else None
        rotated = _median_delay(by_angle.get(90, []), cfg) if 90 in by_angle else None
        decision = rotation_decision(upright, rotated, enabled)
        decision["pair_key"] = key
        decisions.append(decision)
    if not saw_pair:
        return {"status": "switch_off" if not enabled else "not_collected", "pairs": []}
    return {"status": "ran", "pairs": decisions}


def _median_delay(samples, cfg):
    delays = []
    for sample in samples:
        for item in _measure_span(sample, "pos", cfg):
            if item["accepted"]:
                delays.append(item["delay_ms"])
    return _median(delays)


def main():
    parser = argparse.ArgumentParser(description="前额相对脸颊的峰到达时间差，初版训练入口")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--data-root", action="append", default=[])
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--skip-self-check", action="store_true")
    parser.add_argument("--rotation-control", dest="rotation", action="store_true")
    parser.add_argument("--no-rotation-control", dest="rotation", action="store_false")
    parser.set_defaults(rotation=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.rotation is not None:
        cfg["rotation_control"] = args.rotation

    report = {"experiment": cfg.get("experiment", "exp003_region_arrival")}
    if not args.skip_self_check:
        report["self_check"] = run_self_check()
    if not args.self_check_only:
        records = inventory(args.data_root)
        report["inventory"] = summarize_inventory(records)
        usable = usable_records(records)
        report["usable_clip_count"] = len(usable)
        if not usable:
            report["dataset_run"] = {
                "status": "no_usable_video",
                "missing": [
                    "户外步行、手机自拍",
                    "步伐或树影落进心率带",
                    "同一张脸静止时手机转 90 度的成对视频",
                    "任何带面部画面和接触式脉搏的视频或数组",
                ],
            }
        else:
            clips = [load_clip(item) for item in usable]
            report["dataset_run"] = run_dataset(clips, cfg)

    out_dir = HERE / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(report)
    (out_dir / "run.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
