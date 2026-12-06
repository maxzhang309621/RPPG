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
    prepared = {
        **{key: clip[key] for key in ("clip_id", "subject", "path", "fs", "rotation_deg", "pair_key")},
        "rgb_f": rgb_f,
        "rgb_c": rgb_c,
        "rgb_b": rgb_b,
        "bvp": clip["bvp"],
        "background_fraction": fraction,
    }
    for key in ("dataset", "tier", "light", "motion", "note", "start_frame", "n_frames", "face_detect_rate"):
        if key in clip:
            prepared[key] = clip[key]
    return prepared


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


def _compact_window(item):
    keys = (
        "projection",
        "frequency_hz",
        "delay_ms",
        "delay_std_ms",
        "n_beats",
        "n_gated",
        "lag_ms",
        "polarity_flipped",
        "vetoed_hz",
        "contact_match_rate",
        "forehead_contact_jitter_ms",
        "cheek_contact_jitter_ms",
        "accepted",
        "reason",
        "start",
        "clip_id",
    )
    return {key: item.get(key) for key in keys}


def _measure_modes(sample, cfg, weights):
    measured = {
        "green_combo_pos": [_compact_window(item) for item in _measure_span(sample, "pos", cfg)],
        "luminance": [_compact_window(item) for item in _measure_span(sample, "luma", cfg)],
    }
    if weights is not None:
        measured["green_combo_fit"] = [_compact_window(item) for item in _measure_span(sample, weights, cfg)]
    return measured


def _any_accepted(measured, names=("green_combo_pos", "luminance")):
    for name in names:
        if any(item["accepted"] for item in measured.get(name, [])):
            return True
    return False


def _clip_report(sample, measured):
    return {
        "clip_id": sample["clip_id"],
        "dataset": sample.get("dataset"),
        "tier": sample.get("tier"),
        "subject": sample["subject"],
        "path": sample["path"],
        "light": sample.get("light"),
        "motion": sample.get("motion"),
        "note": sample.get("note"),
        "start_frame": sample.get("start_frame"),
        "n_frames": sample.get("n_frames", len(sample["bvp"])),
        "fs": sample["fs"],
        "face_detect_rate": sample.get("face_detect_rate"),
        "background_fraction": sample["background_fraction"],
        "rotation_deg": sample["rotation_deg"],
        "projections": measured,
    }


def _fit_weights(samples, cfg):
    pieces = _fit_samples(samples, cfg)
    if not pieces:
        return None, None, None
    weights, before, after = fit_green_weights(
        pieces, steps=int(cfg["fit_steps"]), lr=float(cfg["fit_lr"]), band=(cfg["band_lo"], cfg["band_hi"])
    )
    return weights, before, after


def _write_roi(clip, roi_dir):
    if not roi_dir or clip["frames"] is None or not len(clip["frames"]):
        return
    from sources import save_roi_preview

    preview = Path(roi_dir) / f"{clip['clip_id']}.jpg"
    preview.parent.mkdir(parents=True, exist_ok=True)
    mid = len(clip["frames"]) // 2
    points = None if clip["landmarks"] is None else clip["landmarks"][mid]
    save_roi_preview(clip["frames"][mid], points, preview)


def _drop_frames(clip):
    clip["frames"] = None


def run_local_debug(args, cfg):
    """每套最多 max_subjects 人，每段 max_seconds 秒。失败再试一次 20 秒之后的同样长度。"""
    from sources import (
        close_mmpd,
        mmpd_subject_ids,
        mmpd_targets,
        open_mmpd,
        pure_targets,
        read_pure,
        read_ubfc,
        slice_mmpd,
        summarize_mmpd_labels,
        ubfc_targets,
    )

    print("local debug: locating short clips", file=sys.stderr)
    fs_nominal = 30.0
    max_frames = max(1, int(round(float(args.max_seconds) * fs_nominal)))
    retry_start = int(round(20.0 * fs_nominal))
    face_model = args.face_model or None
    groups = []

    if args.pure_root:
        clips = []
        for path in pure_targets(args.pure_root, args.max_subjects):
            print(f"PURE {path.name} first slice", file=sys.stderr)
            first = read_pure(path, 0, max_frames, face_model)
            clips.append(("first", first, path))
        groups.append({"name": "PURE_indoor", "tier": "indoor_debug", "kind": "pure", "pending": clips})

    if args.ubfc_root:
        clips = []
        for path in ubfc_targets(args.ubfc_root, args.max_subjects):
            print(f"UBFC {path.name} first slice", file=sys.stderr)
            first = read_ubfc(path, 0, max_frames, face_model)
            clips.append(("first", first, path))
        groups.append({"name": "UBFC_indoor", "tier": "indoor_debug", "kind": "ubfc", "pending": clips})

    mmpd_summary = None
    if args.mmpd_root:
        print("MMPD labels (no video)", file=sys.stderr)
        mmpd_summary = summarize_mmpd_labels(args.mmpd_root)
        subject_ids = mmpd_subject_ids(args.mmpd_root, args.max_subjects)
        for tier, light, motion in (
            ("mmpd_stationary", "LED-low", "Stationary"),
            ("mmpd_walking", "LED-low", "Walking"),
        ):
            pending = []
            for item in mmpd_targets(args.mmpd_root, subject_ids, light, motion):
                print(f"MMPD queued {item['path'].name} {light} {motion}", file=sys.stderr)
                pending.append({"path": item["path"], "subject": item["subject"], "tier": tier})
            groups.append({"name": tier, "tier": tier, "kind": "mmpd", "pending": pending})

    group_reports = []
    for group in groups:
        kept_samples = []
        clip_reports = []
        for pending in group["pending"]:
            kind = group["kind"]
            bundle = None
            if kind == "mmpd":
                print(f"MMPD load {pending['path'].name}", file=sys.stderr)
                bundle = open_mmpd(pending["path"])
                first = slice_mmpd(bundle, 0, max_frames, face_model, pending["tier"], pending["subject"])
            else:
                _, first, path = pending
            prepared = _prepare_clip(first)
            _write_roi(first, args.roi_dir)
            _drop_frames(first)
            pos_luma = _measure_modes(prepared, cfg, None)
            chosen = prepared
            chosen_measured = pos_luma
            if not _any_accepted(pos_luma):
                print(f"retry later slice {prepared['clip_id']}", file=sys.stderr)
                if kind == "pure":
                    second = read_pure(path, retry_start, max_frames, face_model)
                elif kind == "ubfc":
                    second = read_ubfc(path, retry_start, max_frames, face_model)
                else:
                    second = slice_mmpd(bundle, retry_start, max_frames, face_model, pending["tier"], pending["subject"])
                _write_roi(second, args.roi_dir)
                second_sample = _prepare_clip(second)
                _drop_frames(second)
                second_measured = _measure_modes(second_sample, cfg, None)
                clip_reports.append({**_clip_report(prepared, pos_luma), "used": False})
                chosen = second_sample
                chosen_measured = second_measured
            if bundle is not None:
                close_mmpd(bundle)
            kept_samples.append(chosen)
            clip_reports.append({**_clip_report(chosen, chosen_measured), "used": True})
        weights, loss_before, loss_after = _fit_weights(kept_samples, cfg)
        if weights is not None:
            for sample, report in zip(kept_samples, [item for item in clip_reports if item.get("used")]):
                report["projections"]["green_combo_fit"] = [
                    _compact_window(item) for item in _measure_span(sample, weights, cfg)
                ]
                report.pop("fit_pending", None)
        rotation = _rotation_report(kept_samples, cfg)
        group_reports.append(
            {
                "name": group["name"],
                "tier": group["tier"],
                "n_clips_used": len(kept_samples),
                "weights": None if weights is None else [round(float(item), 4) for item in weights],
                "fit_loss_before": loss_before,
                "fit_loss_after": loss_after,
                "fit_note": "权重在同一批短片段上拟合，只作为绿通道组合的另一路。POS 和亮度不依赖这次拟合。",
                "rotation_control": rotation,
                "clips": clip_reports,
            }
        )

    return {
        "status": "debug_subset",
        "what_this_is_not": "不是户外树影实验。没有用时间差换算心率。",
        "max_subjects": int(args.max_subjects),
        "max_seconds": float(args.max_seconds),
        "contact_note": "接触式只有一路指尖或血氧仪脉搏。前额减脸颊是配到同一次接触式峰上的两个皮肤峰之差。相对接触式的误差是这两个峰时刻去掉中位数滞后之后的抖动，不是第二路接触式给出的区域差真值。",
        "mmpd_labels": mmpd_summary,
        "mmpd_author_cross": (
            "Tang 等 arXiv:2302.03840 第 IV.A 节：运动对照排除了自然光，光照对照排除了步行，用来避免混杂。"
            "发布的 mat 里自然光和 Walking 的交叉仍然在，见 mmpd_labels.n_nature_and_walking。"
            "这次步行档只用 LED-low 的 Walking，没有跑这个交叉，也没有把它写成户外树影。"
        ),
        "groups": group_reports,
    }


def main():
    parser = argparse.ArgumentParser(description="前额相对脸颊的峰到达时间差，初版训练入口")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--data-root", action="append", default=[])
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--skip-self-check", action="store_true")
    parser.add_argument("--rotation-control", dest="rotation", action="store_true")
    parser.add_argument("--no-rotation-control", dest="rotation", action="store_false")
    parser.add_argument("--pure-root", default="")
    parser.add_argument("--ubfc-root", default="")
    parser.add_argument("--mmpd-root", default="")
    parser.add_argument("--face-model", default="")
    parser.add_argument("--roi-dir", default="")
    parser.add_argument("--max-subjects", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.set_defaults(rotation=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.rotation is not None:
        cfg["rotation_control"] = args.rotation

    report = {"experiment": cfg.get("experiment", "exp003_region_arrival")}
    if not args.skip_self_check:
        report["self_check"] = run_self_check()
    local_debug = bool(args.pure_root or args.ubfc_root or args.mmpd_root)
    if not args.self_check_only and local_debug:
        report["dataset_run"] = run_local_debug(args, cfg)
    elif not args.self_check_only:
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
