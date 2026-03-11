#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict
import numpy as np

# =========================================================
# Settings
# =========================================================
VALID_GT_LABELS = {
    "water_swallowing", "w_sw", "water",
    "food_swallowing", "f_sw", "food",
    "s_sw",
}
WATER_LABELS = {"water_swallowing", "w_sw", "water"}

# =========================================================
# Utils
# =========================================================
def get_subject_id(name: str, regex: str) -> str:
    m = re.search(regex, name)
    return m.group(1) if m else "Unknown"

def interval_iou(a: Tuple[float, float], b: Tuple[float, float], eps: float = 1e-9) -> float:
    sa, ea = a
    sb, eb = b
    if sa > ea: sa, ea = ea, sa
    if sb > eb: sb, eb = eb, sb
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = (ea - sa) + (eb - sb) - inter
    return inter / (union + eps) if union > 0 else 0.0

def greedy_match_by_iou(
    gt: List[Tuple[float, float]],
    pr: List[Tuple[float, float]],
    iou_thr: float,
):
    if not gt or not pr:
        return [], list(range(len(gt))), list(range(len(pr)))
    used = np.zeros(len(pr), dtype=bool)
    matches = []
    for gi, g in enumerate(gt):
        best_j = -1
        best_iou = -1.0
        for pj, p in enumerate(pr):
            if used[pj]:
                continue
            v = interval_iou(g, p)
            if v >= iou_thr and v > best_iou:
                best_iou = v
                best_j = pj
        if best_j >= 0:
            used[best_j] = True
            matches.append((gi, best_j, best_iou))
    unmatched_gt = [i for i in range(len(gt)) if i not in {m[0] for m in matches}]
    unmatched_pr = [j for j in range(len(pr)) if not used[j]]
    return matches, unmatched_gt, unmatched_pr

# =========================================================
# TXT Readers
# =========================================================
def read_gt_txt_detailed(txt_path: str) -> List[Dict]:
    events = []
    if not os.path.exists(txt_path):
        return events
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 3:
                continue
            try:
                start_t, end_t = float(p[0]), float(p[1])
                raw_label = p[2]
                if raw_label not in VALID_GT_LABELS:
                    continue
                events.append({
                    "start": start_t,
                    "end": end_t,
                    "raw_label": raw_label,
                    "is_water": 1 if raw_label in WATER_LABELS else 0
                })
            except ValueError:
                continue
    return events

def read_pred_txt(txt_path: str) -> List[Dict]:
    events = []
    if not os.path.exists(txt_path):
        return events
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 3:
                continue
            try:
                start_t, end_t = float(p[0]), float(p[1])
                raw_label = p[2]
                label = "water" if raw_label in WATER_LABELS else "others"
                events.append({
                    "start": start_t,
                    "end": end_t,
                    "label": label
                })
            except ValueError:
                continue
    return events

# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default="/home/tsukagoshitoshihiro/workspace/IPSJ2026/cv_results_freeze_03_20251219_163628")
    parser.add_argument("--gt_dir", default="/home/tsukagoshitoshihiro/workspace/ICASSP/Semi_supervise/dataset/test_data")
    parser.add_argument("--subject_regex", default=r"(M\d{2})")
    parser.add_argument("--iou_stage1", type=float, default=0.3)
    parser.add_argument("--iou_stage3", type=float, default=0.3)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    pred_dirs = sorted([d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("predictions_")])

    # =====================================================
    # Accumulators
    # =====================================================
    s1_counts = {"tp": 0, "fp": 0, "fn": 0}
    s3_micro = {k: {"tp": 0, "sys": 0, "gt": 0} for k in ["Water", "Others"]}

    conf_matrix = defaultdict(lambda: defaultdict(int))
    missed_gt = defaultdict(int)
    food_error_breakdown = defaultdict(int)

    # ★ ADD: unmatched prediction breakdown
    pred_only = {"Water": 0, "Others": 0}
    # =====================================================
    # Loop
    # =====================================================
    for pdir in pred_dirs:
        for pred_txt in pdir.glob("*.txt"):
            stem = pred_txt.stem
            gt_txt = Path(args.gt_dir) / f"{stem}.txt"

            gt = read_gt_txt_detailed(str(gt_txt))
            pr = read_pred_txt(str(pred_txt))

            # ---------------- Stage 1 ----------------
            m1, u_gt, u_pr = greedy_match_by_iou(
                [(e["start"], e["end"]) for e in gt],
                [(e["start"], e["end"]) for e in pr],
                args.iou_stage1
            )

            s1_counts["tp"] += len(m1)
            s1_counts["fn"] += len(u_gt)
            s1_counts["fp"] += len(u_pr)

            # Missed GT
            for gi in u_gt:
                label = "Water" if gt[gi]["is_water"] else "Others"
                missed_gt[label] += 1

            # ★ ADD: Unmatched prediction breakdown
            for pj in u_pr:
                cls = "Water" if pr[pj]["label"] == "water" else "Others"
                pred_only[cls] += 1

            # ---------------- Stage 2 ----------------
            for gi, pj, _ in m1:
                gt_cls = "Water" if gt[gi]["is_water"] else "Others"
                pr_cls = "Water" if pr[pj]["label"] == "water" else "Others"

                conf_matrix[gt_cls][pr_cls] += 1

                if gt_cls == "Others" and pr_cls == "Water":
                    food_error_breakdown[gt[gi]["raw_label"]] += 1

            # ---------------- Stage 3 ----------------
            for cls_name, is_w in [("Water", 1), ("Others", 0)]:
                g_sub = [(e["start"], e["end"]) for e in gt if e["is_water"] == is_w]
                p_sub = [(e["start"], e["end"]) for e in pr if (e["label"] == "water") == bool(is_w)]
                m, _, _ = greedy_match_by_iou(g_sub, p_sub, args.iou_stage3)
                s3_micro[cls_name]["tp"] += len(m)
                s3_micro[cls_name]["gt"] += len(g_sub)
                s3_micro[cls_name]["sys"] += len(p_sub)

    # =====================================================
    # Report
    # =====================================================
    def print_metrics(tp, fp, fn, label):
        p = tp / (tp + fp + 1e-9)
        r = tp / (tp + fn + 1e-9)
        f = 2*p*r / (p+r+1e-9)
        print(f"{label:<10} | P={p:.4f} R={r:.4f} F1={f:.4f}")

    print("\n[Stage 1: Detection]")
    print_metrics(s1_counts["tp"], s1_counts["fp"], s1_counts["fn"], "Micro")

    print("\n" + "="*90)
    print(" DETAILED CONFUSION MATRIX (Including Unmatched Predictions) ".center(90))
    print("="*90)

    print(
        f"{'GT Class':<10} | {'Total':<6} || "
        f"{'Pred:Water':<12} | {'Pred:Others':<12} | "
        f"{'Missed(FN)':<10} | {'PredWater-Only':<15} | {'PredOthers-Only':<16}"
    )
    print("-"*90)

    for g in ["Water", "Others"]:
        to_water = conf_matrix[g]["Water"]
        to_others = conf_matrix[g]["Others"]
        missed = missed_gt[g]
        total = to_water + to_others + missed

        pw = pred_only["Water"] if g == "Water" else ""
        po = pred_only["Others"] if g == "Water" else ""

        print(
            f"{g:<10} | {total:<6} || "
            f"{to_water:<12} | {to_others:<12} | "
            f"{missed:<10} | {str(pw):<15} | {str(po):<16}"
        )

    print("-"*90)
    print(" * PredX-Only : Stage1で検出されたが、いずれのGTとも対応しなかった予測")

    print("\n[Misclassified as Water Breakdown]")
    if not food_error_breakdown:
        print(" None")
    else:
        for k, v in sorted(food_error_breakdown.items(), key=lambda x: -x[1]):
            print(f"{k}: {v}")

    print("\n[Stage 3: End-to-End]")
    for cls in ["Others", "Water"]:
        d = s3_micro[cls]
        fn = d["gt"] - d["tp"]
        fp = d["sys"] - d["tp"]
        print_metrics(d["tp"], fp, fn, cls)


if __name__ == "__main__":
    main()
