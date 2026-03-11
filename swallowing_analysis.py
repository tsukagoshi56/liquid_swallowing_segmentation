#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import re
import csv
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple
from sklearn.metrics import precision_recall_fscore_support, classification_report, confusion_matrix

# ==========================
# 1) Config / Utils
# ==========================
@dataclass
class EvalConfig:
    # 推論結果のtxtが入っている親フォルダ (例: ./cv_results_.../)
    # この下に predictions_fold1_M03/ 等がある想定
    results_root: str = "/home/tsukagoshitoshihiro/workspace/IPSJ2026/cv_results_freeze_03_20251219_163628"
    # 正解ラベルのtxtが入っているフォルダ
    real_data_dir: str = "/home/tsukagoshitoshihiro/workspace/ICASSP/Semi_supervise/dataset/test_data"
    
    subject_id_regex: str = r"([A-Z]\d{2})"
    iou_thr_stage1: float = 0.00001
    iou_thr_stage3: float = 0.3

@dataclass
class ErrorRecord:
    err_type: str
    filename: str
    subject_id: str
    iou_thr: float
    gt_start: float = -1.0
    gt_end: float = -1.0
    pred_start: float = -1.0
    pred_end: float = -1.0
    best_iou: float = 0.0

def get_subject_id(filename: str, regex: str) -> str:
    m = re.search(regex, Path(filename).name)
    return m.group(1) if m else "Unknown"

# ==========================
# 2) Data Loading
# ==========================
def load_intervals_from_txt(txt_path: str, label_map: Dict = None) -> List[Dict]:
    """
    txtファイルを読み込み、[{start, end, label_id}] のリストを返す
    """
    events = []
    if not os.path.exists(txt_path):
        return events
    
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3: continue
            
            start, end, lab_str = float(parts[0]), float(parts[1]), parts[2]
            
            # Label mapping
            if label_map:
                if lab_str in label_map:
                    events.append({"start": start, "end": end, "label": label_map[lab_str]})
            else:
                # 評価用(推論結果)の読み込み。
                # 0: food/saliva/others, 1: water, 2: noise
                lid = 1 if "water" in lab_str else 0 # 3クラス中、1以外はOthers扱い
                events.append({"start": start, "end": end, "label": lid, "orig_label": lab_str})
    return events

def _interval_iou(a: Tuple[float, float], b: Tuple[float, float], eps: float = 1e-9) -> float:
    sa, ea = a
    sb, eb = b
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = (ea - sa) + (eb - sb) - inter
    return float(inter / (union + eps)) if union > 0 else 0.0

def _greedy_match_by_iou(gt: List[Tuple[float, float]], pr: List[Tuple[float, float]], iou_thr: float):
    if not gt or not pr:
        return [], list(range(len(gt))), list(range(len(pr)))
    n_gt, n_pr = len(gt), len(pr)
    used = np.zeros(n_pr, dtype=bool)
    matches = []
    for gi in range(n_gt):
        best_j, best_iou = -1, -1.0
        for pj in range(n_pr):
            if used[pj]: continue
            v = _interval_iou(gt[gi], pr[pj])
            if v >= iou_thr and v > best_iou:
                best_iou = v
                best_j = pj
        if best_j != -1:
            used[best_j] = True
            matches.append((gi, best_j, float(best_iou)))
    un_gt = [i for i in range(n_gt) if i not in {m[0] for m in matches}]
    un_pr = [j for j in range(n_pr) if not used[j]]
    return matches, un_gt, un_pr

# ==========================
# 3) Evaluation Logic
# ==========================
def evaluate_all():
    cfg = EvalConfig()
    
    # GTラベルの定義 (元のコードの normalize_swallow_intervals_pairwise は適用済みと仮定)
    gt_label_map = {
        "w_sw": 1, "water_swallowing": 1,
        "f_sw": 0, "food_swallowing": 0,
        "s_sw": 0, "saliva_swallowing": 0
    }

    # 集計用
    all_s2_true, all_s2_pred = [], []
    micro_s3_tp = {"Water": 0, "Others": 0}
    micro_s3_sysout = {"Water": 0, "Others": 0}
    micro_s3_truecnt = {"Water": 0, "Others": 0}
    s1_total_tp = s1_total_fp = s1_total_fn = 0
    
    fold_metrics_s2 = []
    fold_metrics_s3 = []

    # 1. Predictionフォルダを探す
    pred_folders = sorted(glob.glob(os.path.join(cfg.results_root, "predictions_fold*")))
    
    print(f"Found {len(pred_folders)} fold folders.")

    for fold_path in pred_folders:
        fold_name = os.path.basename(fold_path)
        subj = get_subject_id(fold_name, cfg.subject_id_regex)
        
        f_s1_tp = f_s1_fp = f_s1_fn = 0
        f_s2_true, f_s2_pred = [], []
        f_s3_gt = {"Water": 0, "Others": 0}
        f_s3_sys = {"Water": 0, "Others": 0}
        f_s3_tp = {"Water": 0, "Others": 0}

        # 2. フォルダ内の各予測ファイルについて処理
        pred_files = glob.glob(os.path.join(fold_path, "*.txt"))
        for pf in pred_files:
            fname = os.path.basename(pf)
            gt_path = os.path.join(cfg.real_data_dir, fname)
            
            # データの読み込み
            gt_events = load_intervals_from_txt(gt_path, gt_label_map)
            pr_events = load_intervals_from_txt(pf) # 0: Others, 1: Water

            # 分離
            gt_sw_ivs = [(e["start"], e["end"]) for e in gt_events]
            gt_labels = [e["label"] for e in gt_events]
            
            pr_sw_ivs = [(e["start"], e["end"]) for e in pr_events]
            pr_labels = [e["label"] for e in pr_events]

            # Stage 1: Localization (Label agnostic)
            m1, un_gt1, un_pr1 = _greedy_match_by_iou(gt_sw_ivs, pr_sw_ivs, cfg.iou_thr_stage1)
            f_s1_tp += len(m1)
            f_s1_fn += len(un_gt1)
            f_s1_fp += len(un_pr1)

            # Stage 2: Classification (Matched TPのみ)
            for gi, pi, _ in m1:
                f_s2_true.append(gt_labels[gi])
                f_s2_pred.append(pr_labels[pi])

            # Stage 3: End-to-End
            # GT counts
            f_s3_gt["Water"] += sum(1 for l in gt_labels if l == 1)
            f_s3_gt["Others"] += sum(1 for l in gt_labels if l == 0)

            # Pred counts
            pr_water_ivs = [iv for iv, l in zip(pr_sw_ivs, pr_labels) if l == 1]
            pr_others_ivs = [iv for iv, l in zip(pr_sw_ivs, pr_labels) if l == 0]
            f_s3_sys["Water"] += len(pr_water_ivs)
            f_s3_sys["Others"] += len(pr_others_ivs)

            # Matches
            gt_water_ivs = [iv for iv, l in zip(gt_sw_ivs, gt_labels) if l == 1]
            gt_others_ivs = [iv for iv, l in zip(gt_sw_ivs, gt_labels) if l == 0]
            
            mw, _, _ = _greedy_match_by_iou(gt_water_ivs, pr_water_ivs, cfg.iou_thr_stage3)
            mo, _, _ = _greedy_match_by_iou(gt_others_ivs, pr_others_ivs, cfg.iou_thr_stage3)
            f_s3_tp["Water"] += len(mw)
            f_s3_tp["Others"] += len(mo)

        # Fold集計
        s1_total_tp += f_s1_tp
        s1_total_fp += f_s1_fp
        s1_total_fn += f_s1_fn
        all_s2_true.extend(f_s2_true)
        all_s2_pred.extend(f_s2_pred)
        
        for cls in ["Water", "Others"]:
            micro_s3_tp[cls] += f_s3_tp[cls]
            micro_s3_sysout[cls] += f_s3_sys[cls]
            micro_s3_truecnt[cls] += f_s3_gt[cls]

        # Foldごとの指標計算 (Macro用)
        # Stage 2
        p2, r2, f2, _ = precision_recall_fscore_support(f_s2_true, f_s2_pred, labels=[0, 1], zero_division=0)
        fold_metrics_s2.append({
            "Water": {"p": p2[1], "r": r2[1], "f": f2[1]},
            "Others": {"p": p2[0], "r": r2[0], "f": f2[0]}
        })
        # Stage 3
        s3_fold = {}
        for c in ["Water", "Others"]:
            p = f_s3_tp[c] / (f_s3_sys[c] + 1e-9)
            r = f_s3_tp[c] / (f_s3_gt[c] + 1e-9)
            f = 2 * p * r / (p + r + 1e-9)
            s3_fold[c] = {"p": p, "r": r, "f": f}
        fold_metrics_s3.append(s3_fold)

        print(f"Processed {fold_name}: S3 Water F1 = {s3_fold['Water']['f']:.4f}")

    # ==========================
    # Final Report (Micro & Macro)
    # ==========================
    print("\n" + "="*80)
    print("FINAL AGGREGATED RESULTS (From saved TXT predictions)")
    print("="*80)

    # Stage 1
    s1_rec = s1_total_tp / (s1_total_tp + s1_total_fn + 1e-9)
    s1_pre = s1_total_tp / (s1_total_tp + s1_total_fp + 1e-9)
    print(f"[Stage 1] Localization: Recall={s1_rec:.4f}, Precision={s1_pre:.4f}")

    # Stage 2
    print("\n[Stage 2: Classification (Water vs Others)]")
    s2_micro = precision_recall_fscore_support(all_s2_true, all_s2_pred, labels=[0, 1], zero_division=0)
    print("-" * 80)
    print(f"{'Class':<10} | {'Micro P':<8} | {'Micro R':<8} | {'Micro F1':<8} || {'Macro F1 (Mean±Std)':<20}")
    print("-" * 80)
    for name, idx in [("Others", 0), ("Water", 1)]:
        f_vals = [m[name]["f"] for m in fold_metrics_s2]
        print(f"{name:<10} | {s2_micro[0][idx]:.4f}   | {s2_micro[1][idx]:.4f}   | {s2_micro[2][idx]:.4f}   || {np.mean(f_vals):.3f}±{np.std(f_vals):.3f}")

    # Stage 3
    print("\n[Stage 3: End-to-End]")
    print("-" * 80)
    print(f"{'Class':<10} | {'Micro P':<8} | {'Micro R':<8} | {'Micro F1':<8} || {'Macro F1 (Mean±Std)':<20}")
    print("-" * 80)
    for name in ["Others", "Water"]:
        p_mic = micro_s3_tp[name] / (micro_s3_sysout[name] + 1e-9)
        r_mic = micro_s3_tp[name] / (micro_s3_truecnt[name] + 1e-9)
        f_mic = 2 * p_mic * r_mic / (p_mic + r_mic + 1e-9)
        f_vals = [m[name]["f"] for m in fold_metrics_s3]
        print(f"{name:<10} | {p_mic:.4f}   | {r_mic:.4f}   | {f_mic:.4f}   || {np.mean(f_vals):.3f}±{np.std(f_vals):.3f}")

if __name__ == "__main__":
    evaluate_all()