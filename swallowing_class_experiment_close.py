#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import re
import json
import math
import csv
import random
import logging
import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
import torchaudio.transforms as T
from tqdm import tqdm
from collections import Counter
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import precision_recall_fscore_support, classification_report, confusion_matrix

# ==========================
# Dependencies (project-local)
# ==========================
try:
    from transformers import WavLMModel
except ImportError:
    raise SystemExit("Error: transformers not found (pip install transformers)")

try:
    from models import EventDetector
    from metrics import extract_food_type  # あるなら使う（無ければunknown扱い）
except Exception:
    extract_food_type = None

# ==========================
# 1) Config / utils
# ==========================
@dataclass
class Config:
    # Paths
    real_data_dir: str = "/home/tsukagoshitoshihiro/workspace/ICASSP/Semi_supervise/dataset/test_data"
    train_json: str = "./json/eat_conbined.json"  # train only
    processed_data_dir: str = "./processed_combined_cache_3class"
    
    # 実行日時を含めたフォルダ名（実験ごとの混在防止）
    _ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir: str = f"./cv_results_combined_{_ts}"
    
    detection_model_dir: str = "./results_20251122_top/2class_swallowing_vs_others"
    base_dir: str = "."

    # Repro / device
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    subject_id_regex: str = r"([A-Z]\d{2})"

    # Audio
    sample_rate: int = 16000
    target_sec: float = 1
    target_len: int = int(sample_rate * target_sec)

    # Detector inference (sliding window + max merge)
    ssl_hop_length: int = 320
    det_chunk_sec: float = 10.0
    det_overlap_sec: float = 3.0
    det_threshold: float = 0.5
    mining_det_threshold: float = 0.00005
    iou_thr_stage1: float = 0.01
    iou_thr_stage3: float = 0.01
    max_dur: float = 0.5
    max_gap: float = 0.2

    # Classifier
    num_classes: int = 3  # 0:Food, 1:Water, 2:Noise
    batch_size: int = 64
    max_epochs: int = 500
    patience: int = 30
    lr_head: float = 1e-4
    decision_threshold: float = 0.5

    # Augment
    augment_prob: float = 0.6
    noise_level: float = 0.005
    
    # --- Mixup Params ---
    mixup_alpha: float = 1   # Beta distribution param
    mixup_prob: float = 0.5    # Probability to apply mixup in a batch


def setup_logger(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(output_dir, f"train_{ts}.log")
    logger = logging.getLogger("Experiment")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_file, encoding="utf-8"); fh.setFormatter(fmt)
    sh = logging.StreamHandler(); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_subject_id(filename: str, regex: str) -> str:
    m = re.search(regex, Path(filename).name)
    return m.group(1) if m else "Unknown"


# ==========================
# Mixup Utils
# ==========================
def mixup_data(x, y, alpha=1.0, device='cuda'):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    '''Mixup loss: linear combination of loss for y_a and y_b'''
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ==========================
# 2) GT parsing + normalization
# ==========================
def normalize_swallow_intervals_pairwise(
    intervals: List[Tuple[float, float]],
    max_dur: float = 0.5,
    max_gap: float = 0.2,
) -> List[Tuple[float, float]]:
    """
    短い嚥下が連続する場合のpairwise merge
    """
    if not intervals:
        return []
    xs = sorted([(float(s), float(e)) for s, e in intervals], key=lambda x: x[0])
    out, i, n = [], 0, len(xs)
    while i < n:
        if i + 1 < n:
            s1, e1 = xs[i]
            s2, e2 = xs[i + 1]
            dur1, dur2 = e1 - s1, e2 - s2
            gap = s2 - e1
            if (dur1 <= max_dur) and (dur2 <= max_dur) and (0.0 <= gap <= max_gap):
                out.append((s1, e2))
                i += 2
                continue
        out.append(xs[i])
        i += 1
    return out


def get_ground_truth_events(txt_path: str) -> List[Dict]:
    """
    return: list of {start,end,label}, label: 0=Food(or saliva), 1=Water
    """
    if not os.path.exists(txt_path):
        return []

    label_map = {
        "w_sw": 1, "water_swallowing": 1,
        "f_sw": 0, "food_swallowing": 0,
        "s_sw": 0, "saliva_swallowing": 0
    }

    raw = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and parts[2] in label_map:
                raw.append({
                    "start": float(parts[0]),
                    "end": float(parts[1]),
                    "label": int(label_map[parts[2]]),
                })

    # swallow intervals (Food+Water) normalize
    sw = [(e["start"], e["end"]) for e in raw if e["label"] in (0, 1)]
    sw = normalize_swallow_intervals_pairwise(sw)

    out = []
    for (s, e) in sw:
        labs = [ev["label"] for ev in raw if not (ev["end"] < s or ev["start"] > e)]
        lab = 1 if 1 in labs else 0
        out.append({"start": s, "end": e, "label": lab})
    return out


# ==========================
# 3) Models
# ==========================
class WavLMClassifier(nn.Module):
    def __init__(self, num_classes=3, freeze_layers=10):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        
        # 1. Feature Extractor (CNN部分) は常にフリーズ
        for p in self.wavlm.feature_extractor.parameters():
            p.requires_grad = False
            
        # 2. Transformer Encoder Layers の制御
        for name, param in self.wavlm.encoder.layers.named_parameters():
            # nameは "0.attention..." のような形式
            layer_idx = int(name.split(".")[0])
            if layer_idx < freeze_layers:
                param.requires_grad = False
            else:
                param.requires_grad = True # 上位層は学習させる

        # Attention Pooling と Head
        self.attn = nn.Sequential(
            nn.Linear(768, 128), 
            nn.Tanh(), 
            nn.Linear(128, 1)
        )
        self.head = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
            
        outputs = self.wavlm(x)
        h = outputs.last_hidden_state

        w = torch.softmax(self.attn(h), dim=1)
        h = torch.sum(h * w, dim=1)
        return self.head(h)


def _ensure_logits_C_T(x: torch.Tensor, n_classes: int) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        x = x[0]
    if x.dim() == 3:
        x = x.squeeze(0)
    if x.dim() != 2:
        raise RuntimeError(f"Unexpected detector output shape: {tuple(x.shape)}")
    if x.shape[0] != n_classes and x.shape[1] == n_classes:
        x = x.transpose(0, 1)
    if x.shape[0] != n_classes:
        raise RuntimeError(f"Detector logits class-dim mismatch: got {tuple(x.shape)} expected C={n_classes}")
    return x  # (C,T)


def _probs_to_intervals(
    probs_C_T: torch.Tensor,
    threshold: float,
    hop_time: float,
    class_names: List[str],
) -> Dict[str, List[Tuple[float, float]]]:
    probs = probs_C_T.detach().cpu().numpy()
    out = {cn: [] for cn in class_names}
    for ci, cn in enumerate(class_names):
        mask = probs[ci] >= threshold
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        s = idx[0]
        prev = idx[0]
        for t in idx[1:]:
            if t == prev + 1:
                prev = t
            else:
                out[cn].append((float(s * hop_time), float((prev + 1) * hop_time)))
                s = t
                prev = t
        out[cn].append((float(s * hop_time), float((prev + 1) * hop_time)))
    return out


def run_detector_inference_sliding_maxmerge(
    wav_1d: torch.Tensor,
    detector: nn.Module,
    cfg: Config,
    threshold: float,
    class_names: List[str],
) -> Dict[str, List[Tuple[float, float]]]:
    detector.eval()
    if wav_1d.dim() == 2:
        wav_1d = wav_1d.mean(0)
    wav_1d = wav_1d.contiguous()

    sr = cfg.sample_rate
    hop = int(cfg.ssl_hop_length)
    hop_time = hop / sr

    chunk_sec = float(cfg.det_chunk_sec)
    overlap_sec = float(cfg.det_overlap_sec)
    step_sec = chunk_sec - overlap_sec
    if step_sec <= 0:
        step_sec = chunk_sec

    total_samples = int(wav_1d.numel())
    if total_samples <= 0:
        return {cn: [] for cn in class_names}

    chunk_samples = int(chunk_sec * sr)
    step_samples = int(step_sec * sr)

    total_frames = max(1, int(math.ceil(total_samples / hop)))
    C = len(class_names)
    global_probs = np.zeros((C, total_frames), dtype=np.float32)

    if total_samples <= chunk_samples:
        num_chunks = 1
    else:
        num_chunks = int(math.ceil(max(0, total_samples - chunk_samples) / step_samples)) + 1

    device = torch.device(cfg.device)
    wav_1d = wav_1d.to(device)

    with torch.no_grad():
        for i in range(num_chunks):
            s_samp = i * step_samples
            e_samp = min(s_samp + chunk_samples, total_samples)
            seg = wav_1d[s_samp:e_samp]
            if seg.numel() == 0:
                continue
            if seg.numel() < sr:
                seg = F.pad(seg, (0, sr - seg.numel()))
            inp = seg.unsqueeze(0)
            out = detector(inp)
            logits = _ensure_logits_C_T(out, n_classes=C)
            probs = torch.softmax(logits, dim=0).detach().cpu().numpy()

            Tseg = probs.shape[1]
            g0 = s_samp // hop
            g1 = min(total_frames, g0 + Tseg)
            if g0 >= total_frames:
                continue
            local_len = g1 - g0
            if local_len > 0:
                global_probs[:, g0:g1] = np.maximum(global_probs[:, g0:g1], probs[:, :local_len])

    intervals = _probs_to_intervals(
        torch.from_numpy(global_probs),
        threshold=threshold,
        hop_time=hop_time,
        class_names=class_names
    )

    if "sw" in intervals:
        intervals["sw"] = normalize_swallow_intervals_pairwise(intervals["sw"], max_dur=cfg.max_dur, max_gap=cfg.max_gap)

    return intervals


# ==========================
# 4) Preprocess: real(Detector-based) + json(train)
# ==========================
def process_json_data(json_path: str, out_dir: str, cfg: Config, logger: logging.Logger) -> List[Dict]:
    if not os.path.exists(json_path):
        logger.warning(f"JSON not found: {json_path}")
        return []

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    binary_map = {"water_swallowing": 1, "food_swallowing": 0, "saliva_swallowing": 0}
    processed = []
    for item in tqdm(data, desc="JSON->segments", leave=False):
        wav_path = Path(cfg.base_dir) / item["path"]
        if not wav_path.exists():
            continue
        try:
            wav, sr = torchaudio.load(str(wav_path))
            if sr != cfg.sample_rate:
                wav = T.Resample(sr, cfg.sample_rate)(wav)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)

            subj = get_subject_id(str(wav_path), cfg.subject_id_regex)
            fname = wav_path.stem

            for key, lab in binary_map.items():
                timestamps = item.get("timestamps", {}).get(key, [])
                for i, (_st, ed) in enumerate(timestamps):
                    ed = float(ed)
                    end_idx = int(ed * cfg.sample_rate)
                    start_idx = end_idx - cfg.target_len
                    s = max(0, start_idx)
                    seg = wav[:, s:end_idx]

                    target = torch.zeros(1, cfg.target_len)
                    vlen = min(seg.shape[1], cfg.target_len)
                    target[:, :vlen] = seg[:, -vlen:]

                    save_path = os.path.join(out_dir, f"{subj}_{fname}_JSON_{key}_{i}_{lab}.wav")
                    torchaudio.save(save_path, target, cfg.sample_rate)
                    processed.append({"wav_path": save_path, "label": lab, "subject_id": subj, "source": "json"})
        except Exception as e:
            logger.warning(f"JSON process error {wav_path}: {e}")
    return processed


def preprocess_with_mining_and_json(
    wav_files: List[str],
    json_files: List[str],
    detector: nn.Module,
    out_dir: str,
    cfg: Config,
    logger: logging.Logger,
) -> List[Dict]:
    # Cache reuse check
    if os.path.exists(out_dir) and len(glob.glob(os.path.join(out_dir, "*.wav"))) > 0:
        logger.info(f"Using existing cache: {out_dir}")
        processed = []
        for f in glob.glob(os.path.join(out_dir, "*.wav")):
            try:
                parts = Path(f).stem.split("_")
                label = int(parts[-1])
                subj = parts[0]
                source = "json" if "JSON" in Path(f).stem else "real"
                processed.append({"wav_path": f, "label": label, "subject_id": subj, "source": source})
            except:
                pass
        return processed

    os.makedirs(out_dir, exist_ok=True)
    processed = []
    counts = Counter()

    # ---- Real Data Processing (Detector Output Base) ----
    logger.info("Processing real data (Detector-based mining)...")
    
    for wav_path in tqdm(wav_files, desc="Processing Real", leave=False):
        try:
            # 1. Load Audio
            wav, sr = torchaudio.load(wav_path)
            if sr != cfg.sample_rate:
                wav = T.Resample(sr, cfg.sample_rate)(wav)
                sr = cfg.sample_rate
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            
            wav_flat = wav.squeeze(0)
            subj = get_subject_id(wav_path, cfg.subject_id_regex)
            fname = Path(wav_path).stem
            
            # 2. Get Ground Truth (for labeling)
            gt_events = get_ground_truth_events(str(Path(wav_path).with_suffix(".txt")))
            
            # 3. Run Detector
            det_intervals = run_detector_inference_sliding_maxmerge(
                wav_flat, detector, cfg,
                threshold=cfg.mining_det_threshold,
                class_names=["sw", "others"]
            )
            candidates = det_intervals.get("sw", [])

            # 4. Match & Extract
            n_noise_extracted = 0
            
            for i, (ds, de) in enumerate(candidates):
                detected_interval = (ds, de)
                
                # Check overlap with any GT event
                best_iou = 0.0
                matched_label = -1
                
                for gt in gt_events:
                    iou = _interval_iou(detected_interval, (gt["start"], gt["end"]))
                    if iou > 0.01:
                        if iou > best_iou:
                            best_iou = iou
                            matched_label = gt["label"]
                
                # Determine final label
                final_label = -1
                kind_str = ""
                
                if matched_label in [0, 1]:
                    # TP
                    final_label = matched_label
                    kind_str = "TP"
                else:
                    # Noise (FP of detector)
                    final_label = 2
                    kind_str = "Noise"
                
                # Limit noise samples
                if final_label == 2:
                    if n_noise_extracted > len(gt_events) * 3 + 5:
                        continue
                    n_noise_extracted += 1

                # 5. Cut Segment (Center-based)
                center_sec = (ds + de) / 2.0
                center_idx = int(center_sec * sr)
                start_idx = max(0, center_idx - cfg.target_len // 2)
                end_idx = start_idx + cfg.target_len
                
                # Boundary check
                if end_idx > wav.shape[1]:
                    start_idx = max(0, wav.shape[1] - cfg.target_len)
                    end_idx = wav.shape[1]

                seg = wav[:, start_idx:end_idx]
                
                # Pad if too short
                target = torch.zeros(1, cfg.target_len)
                vlen = min(seg.shape[1], cfg.target_len)
                if vlen > 0:
                    target[:, :vlen] = seg[:, :vlen]
                else:
                    continue

                # Save
                save_path = os.path.join(out_dir, f"{subj}_{fname}_{kind_str}_{i}_{final_label}.wav")
                torchaudio.save(save_path, target, sr)
                
                processed.append({
                    "wav_path": save_path, 
                    "label": final_label, 
                    "subject_id": subj, 
                    "source": "real"
                })
                counts[final_label] += 1

        except Exception as e:
            logger.warning(f"Process error {wav_path}: {e}")

    # ---- json train segments ----
    logger.info("Integrating JSON train segments...")
    for jf in json_files:
        segs = process_json_data(jf, out_dir, cfg, logger)
        processed.extend(segs)
        for s in segs:
            counts[s["label"]] += 1

    logger.info(f"Total Stats: Food={counts[0]}, Water={counts[1]}, Noise={counts[2]}")
    return processed


# ==========================
# 5) Dataset
# ==========================
class SwallowDataset(torch.utils.data.Dataset):
    def __init__(self, segments, cfg: Config, mode="train"):
        self.samples = segments
        self.cfg = cfg
        self.mode = mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        wav, sr = torchaudio.load(item["wav_path"])
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.cfg.sample_rate:
            wav = T.Resample(sr, self.cfg.sample_rate)(wav)

        if self.mode == "train" and random.random() < self.cfg.augment_prob:
            wav = wav * random.uniform(0.8, 1.2)
            wav = wav + torch.randn_like(wav) * self.cfg.noise_level

        return wav.squeeze(0), torch.tensor(int(item["label"]), dtype=torch.long)


# ==========================
# 6) Matching + Error dump
# ==========================
def _interval_iou(a: Tuple[float, float], b: Tuple[float, float], eps: float = 1e-9) -> float:
    sa, ea = a
    sb, eb = b
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = (ea - sa) + (eb - sb) - inter
    return float(inter / (union + eps)) if union > 0 else 0.0


def _greedy_match_by_iou(
    gt: List[Tuple[float, float]],
    pr: List[Tuple[float, float]],
    iou_thr: float
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    if not gt or not pr:
        return [], list(range(len(gt))), list(range(len(pr)))

    n_gt, n_pr = len(gt), len(pr)
    used = np.zeros(n_pr, dtype=bool)
    matches = []
    for gi in range(n_gt):
        best_j, best_iou = -1, -1.0
        for pj in range(n_pr):
            if used[pj]:
                continue
            v = _interval_iou(gt[gi], pr[pj])
            if v >= iou_thr and v > best_iou:
                best_iou = v
                best_j = pj
        if best_j != -1:
            used[best_j] = True
            matches.append((gi, best_j, float(best_iou)))

    unmatched_gt = [i for i in range(n_gt) if i not in {m[0] for m in matches}]
    unmatched_pr = [j for j in range(n_pr) if not used[j]]
    return matches, unmatched_gt, unmatched_pr


def _gt_events_to_sw_classes(gt_events: List[Dict]) -> Tuple[List[Tuple[float, float]], List[int]]:
    sw, y = [], []
    for ev in gt_events:
        lab = int(ev["label"])
        if lab not in (0, 1):
            continue
        sw.append((float(ev["start"]), float(ev["end"])))
        y.append(1 if lab == 1 else 0)
    return sw, y


def _classifier_predict_water_vs_others(
    classifier: nn.Module,
    wav_1d: torch.Tensor,
    sr: int,
    interval: Tuple[float, float],
    cfg: Config
) -> Tuple[int, float]:
    """
    3クラス分類を行い、最も確率の高いクラスIDと、その確率(confidence)を返す。
    """
    (s, e) = interval
    c_idx = int(((s + e) / 2) * sr)
    s_idx = max(0, c_idx - cfg.target_len // 2)
    seg = wav_1d[s_idx:s_idx + cfg.target_len]
    
    # パディング処理
    if seg.numel() < cfg.target_len:
        seg = F.pad(seg, (0, cfg.target_len - seg.numel()))

    with torch.no_grad():
        logits = classifier(seg.unsqueeze(0).to(cfg.device))
        prob = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_id = int(np.argmax(prob)) # 単純に確率最大のクラスを選ぶ
        conf = float(prob[pred_id])

    return pred_id, conf


@dataclass
class WaterErrorRecord:
    err_type: str
    wav_path: str
    subject_id: str
    food_type: str
    iou_thr: float
    gt_start: float = -1.0
    gt_end: float = -1.0
    pred_start: float = -1.0
    pred_end: float = -1.0
    best_iou: float = 0.0
    pred_conf: float = -1.0
    note: str = ""


def _save_audio_clip(wav_1d: torch.Tensor, sr: int, start_sec: float, end_sec: float, out_path: str, pad_sec: float):
    s = max(0, int((start_sec - pad_sec) * sr))
    e = min(int(wav_1d.numel()), int((end_sec + pad_sec) * sr))
    clip = wav_1d[s:e].detach().cpu().unsqueeze(0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torchaudio.save(out_path, clip, sr)

def print_final_evaluation_report_cascade(
    classifier: nn.Module,
    detector: nn.Module,
    test_files_real: List[str],
    cfg: Config,
    iou_thr_stage1: float,
    iou_thr_stage3: float,
    dump_errors_dir: str,
    max_errors_per_type: int,
    error_pad_sec: float,
    prediction_dir: str = None,
):
    """
    戻り値:
      - water_f1_s3 (float): Stage3 Water F1
      - stats (dict): Stage1, Stage3のカウント
      - stage2_data (tuple): (y_true_list, y_pred_list) for Stage2
    """
    classifier.eval()
    detector.eval()

    if prediction_dir:
        os.makedirs(prediction_dir, exist_ok=True)

    s1_tp = s1_fp = s1_fn = 0
    stage2_true, stage2_pred = [], []
    s3_gt_counts = {"Water": 0, "Others": 0}
    s3_sys_counts = {"Water": 0, "Others": 0}
    s3_tp = {"Water": 0, "Others": 0}
    water_errors: List[WaterErrorRecord] = []
    fp_water_cnt = fn_water_cnt = confused_cnt = 0

    id_to_label = {0: "food_swallowing", 1: "water_swallowing", 2: "noise"}

    for wav_path in test_files_real:
        wav, sr = torchaudio.load(wav_path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != cfg.sample_rate:
            wav = T.Resample(sr, cfg.sample_rate)(wav)
            sr = cfg.sample_rate
        wav_flat = wav.squeeze(0).to(cfg.device)

        gt_events = get_ground_truth_events(str(Path(wav_path).with_suffix(".txt")))
        gt_sw, gt_y = _gt_events_to_sw_classes(gt_events)
        gt_water = [iv for iv, y in zip(gt_sw, gt_y) if y == 1]
        gt_others = [iv for iv, y in zip(gt_sw, gt_y) if y == 0]

        s3_gt_counts["Water"] += len(gt_water)
        s3_gt_counts["Others"] += len(gt_others)

        # Stage 1: Detector Inference
        det_intervals = run_detector_inference_sliding_maxmerge(
            wav_flat, detector, cfg,
            threshold=cfg.det_threshold,
            class_names=["sw", "others"],
        )
        cand_sw = det_intervals.get("sw", [])

        # Stage 1 Evaluation
        m1, un_gt1, un_pr1 = _greedy_match_by_iou(gt_sw, cand_sw, iou_thr_stage1)
        s1_tp += len(m1)
        s1_fn += len(un_gt1)
        s1_fp += len(un_pr1)

        # Stage 2 Evaluation (Detector TPのみに対する分類精度)
        for (gi, pj, _) in m1:
            pred_id, conf = _classifier_predict_water_vs_others(classifier, wav_flat, sr, cand_sw[pj], cfg)
            
            # GT: 1=Water, 0=Food
            # Pred: 1=Water, 0=Food, 2=Noise (NoiseはOthersとして扱う)
            pred_bin = 1 if pred_id == 1 else 0
            
            stage2_true.append(int(gt_y[gi]))
            stage2_pred.append(int(pred_bin))

        # Stage 3 Evaluation (End-to-End) & TXT Export
        sys_pred_water, sys_pred_others = [], []
        sys_pred_water_meta, sys_pred_others_meta = [], []
        
        file_predictions = [] 

        for iv in cand_sw:
            pred_id, conf = _classifier_predict_water_vs_others(classifier, wav_flat, sr, iv, cfg)
            
            label_str = id_to_label.get(pred_id, "unknown")
            file_predictions.append((iv[0], iv[1], label_str))

            if pred_id == 1:
                sys_pred_water.append(iv)
                sys_pred_water_meta.append((iv, conf))
            else:
                sys_pred_others.append(iv)
                sys_pred_others_meta.append((iv, conf))

        if prediction_dir:
            out_txt_name = Path(wav_path).stem + ".txt"
            out_txt_path = os.path.join(prediction_dir, out_txt_name)
            try:
                with open(out_txt_path, "w", encoding="utf-8") as f:
                    for (s, e, lab) in file_predictions:
                        f.write(f"{s:.4f}\t{e:.4f}\t{lab}\n")
            except Exception as e:
                print(f"Error writing txt for {wav_path}: {e}")

        s3_sys_counts["Water"] += len(sys_pred_water)
        s3_sys_counts["Others"] += len(sys_pred_others)

        m_w3, un_gt_w3, un_pr_w3 = _greedy_match_by_iou(gt_water, sys_pred_water, iou_thr_stage3)
        m_o3, _, _ = _greedy_match_by_iou(gt_others, sys_pred_others, iou_thr_stage3)
        
        s3_tp["Water"] += len(m_w3)
        s3_tp["Others"] += len(m_o3)

        # --- Error Dump処理 ---
        if dump_errors_dir:
            subj = get_subject_id(wav_path, cfg.subject_id_regex)
            food_type = "unknown"
            if extract_food_type is not None:
                try: food_type = extract_food_type(wav_path)
                except: pass

            # FP Water
            for pj in un_pr_w3:
                if fp_water_cnt >= max_errors_per_type: break
                pred_iv = sys_pred_water[pj]
                conf = -1.0
                for (iv, c) in sys_pred_water_meta:
                    if iv == pred_iv: conf = float(c); break
                best_iou = 0.0
                for gt_iv in gt_water:
                    best_iou = max(best_iou, _interval_iou(gt_iv, pred_iv))
                rec = WaterErrorRecord("FP_WATER", wav_path, subj, food_type, float(iou_thr_stage3), pred_start=float(pred_iv[0]), pred_end=float(pred_iv[1]), best_iou=float(best_iou), pred_conf=float(conf), note="pred water but no matched GT water")
                try:
                    out_wav = os.path.join(dump_errors_dir, "FP_WATER", f"{subj}_{Path(wav_path).stem}_pred_{pred_iv[0]:.2f}-{pred_iv[1]:.2f}_conf{conf:.3f}.wav")
                    _save_audio_clip(wav_flat, sr, pred_iv[0], pred_iv[1], out_wav, pad_sec=error_pad_sec)
                    rec.note += f" | clip={out_wav}"
                except: pass
                water_errors.append(rec)
                fp_water_cnt += 1

            # FN Water
            for gi in un_gt_w3:
                if fn_water_cnt >= max_errors_per_type: break
                gt_iv = gt_water[gi]
                rec = WaterErrorRecord("FN_WATER", wav_path, subj, food_type, float(iou_thr_stage3), gt_start=float(gt_iv[0]), gt_end=float(gt_iv[1]), best_iou=0.0, note="GT water missed by sys_pred_water")
                try:
                    out_wav = os.path.join(dump_errors_dir, "FN_WATER", f"{subj}_{Path(wav_path).stem}_gt_{gt_iv[0]:.2f}-{gt_iv[1]:.2f}.wav")
                    _save_audio_clip(wav_flat, sr, gt_iv[0], gt_iv[1], out_wav, pad_sec=error_pad_sec)
                    rec.note += f" | clip={out_wav}"
                except: pass
                water_errors.append(rec)
                fn_water_cnt += 1

            # Confused
            m_conf, _, _ = _greedy_match_by_iou(gt_water, sys_pred_others, iou_thr_stage3)
            for (gi, pj, iou_v) in m_conf:
                if confused_cnt >= max_errors_per_type: break
                gt_iv = gt_water[gi]; pred_iv = sys_pred_others[pj]
                conf = -1.0
                for (iv, c) in sys_pred_others_meta:
                    if iv == pred_iv: conf = float(c); break
                rec = WaterErrorRecord("CONFUSED_WATER_AS_OTHERS", wav_path, subj, food_type, float(iou_thr_stage3), gt_start=float(gt_iv[0]), gt_end=float(gt_iv[1]), pred_start=float(pred_iv[0]), pred_end=float(pred_iv[1]), best_iou=float(iou_v), pred_conf=float(conf), note="GT water localized but classified as Others")
                try:
                    out_wav = os.path.join(dump_errors_dir, "CONFUSED_WATER_AS_OTHERS", f"{subj}_{Path(wav_path).stem}_gt_{gt_iv[0]:.2f}-{gt_iv[1]:.2f}_pred_{pred_iv[0]:.2f}-{pred_iv[1]:.2f}_iou{iou_v:.3f}.wav")
                    _save_audio_clip(wav_flat, sr, min(gt_iv[0], pred_iv[0]), max(gt_iv[1], pred_iv[1]), out_wav, pad_sec=error_pad_sec)
                    rec.note += f" | clip={out_wav}"
                except: pass
                water_errors.append(rec)
                confused_cnt += 1

    print("\n" + "=" * 60)
    print("FINAL EVALUATION REPORT (Argmax Decision, No Threshold)")
    print("=" * 60)
    
    s1_recall = s1_tp / (s1_tp + s1_fn + 1e-9)
    s1_prec = s1_tp / (s1_tp + s1_fp + 1e-9)
    s1_f1 = 2 * s1_prec * s1_recall / (s1_prec + s1_recall + 1e-9)
    print("\n[Stage 1] sw localization (label-agnostic)")
    print(f"  Recall    : {s1_recall:.4f} ({s1_tp}/{s1_tp + s1_fn})")
    print(f"  Precision : {s1_prec:.4f} ({s1_tp}/{s1_tp + s1_fp})")
    print(f"  F1        : {s1_f1:.4f}")

    print("\n[Stage 2] classification on Stage1 TP only (Water vs Others)")
    if len(stage2_true) > 0:
        t = np.array(stage2_true, dtype=int)
        p = np.array(stage2_pred, dtype=int)
        acc = float((t == p).mean())
        print(f"  Accuracy  : {acc:.4f} ({len(t)} samples)")
        print(confusion_matrix(t, p, labels=[0, 1]))
        print("\n" + classification_report(t, p, target_names=["Others", "Water"], digits=4, zero_division=0))
    else:
        print("  (skipped) no Stage1 TP")

    def _prf(tp, sysout, truecnt):
        pr = tp / (sysout + 1e-9)
        rc = tp / (truecnt + 1e-9)
        f1 = 2 * pr * rc / (pr + rc + 1e-9)
        return float(pr), float(rc), float(f1)

    print("\n[Stage 3] end-to-end (includes ghost / class mistakes)")
    print("-" * 75)
    print("  Class      | Precision  | Recall     | F1-Score   | SysOut   | TrueCount")
    print("-" * 75)
    for cls in ["Water", "Others"]:
        p, r, f = _prf(s3_tp[cls], s3_sys_counts[cls], s3_gt_counts[cls])
        print(f"  {cls:<10} | {p:0.4f}     | {r:0.4f}     | {f:0.4f}     | {s3_sys_counts[cls]:<7d} | {s3_gt_counts[cls]:<8d}")
    print("-" * 75)

    if dump_errors_dir and len(water_errors) > 0:
        os.makedirs(dump_errors_dir, exist_ok=True)
        with open(os.path.join(dump_errors_dir, "water_errors.json"), "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in water_errors], f, ensure_ascii=False, indent=2)
        with open(os.path.join(dump_errors_dir, "water_errors.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(water_errors[0]).keys()))
            w.writeheader()
            for r in water_errors: w.writerow(asdict(r))
        print(f"\n[Saved] Water error samples: {len(water_errors)}")

    p_w, _, f_w = _prf(s3_tp["Water"], s3_sys_counts["Water"], s3_gt_counts["Water"])
    stats = {
        "Water": {"tp": int(s3_tp["Water"]), "sysout": int(s3_sys_counts["Water"]), "truecnt": int(s3_gt_counts["Water"])},
        "Others": {"tp": int(s3_tp["Others"]), "sysout": int(s3_sys_counts["Others"]), "truecnt": int(s3_gt_counts["Others"])},
        "Stage1": {"tp": int(s1_tp), "fp": int(s1_fp), "fn": int(s1_fn)},
    }
    
    return float(f_w), stats, (stage2_true, stage2_pred)


# ==========================
# 7) Main
# ==========================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dump_errors_dir", type=str, default="")
    parser.add_argument("--max_errors_per_type", type=int, default=50)
    parser.add_argument("--error_pad_sec", type=float, default=0.3)
    args = parser.parse_args()

    cfg = Config()
    if args.smoke:
        cfg.max_epochs = 1
        cfg.patience = 1

    logger = setup_logger(cfg.output_dir)
    seed_everything(cfg.seed)
    logger.info(f"Device: {cfg.device}")
    logger.info(f"Output Dir: {cfg.output_dir}")

    # 1) detector load
    det_model = EventDetector(
        config={"sr": 16000, "classes": ["sw", "others"], "device": cfg.device},
        ssl_model_name="microsoft/wavlm-base",
        freeze_feature_extractor=True,
        freeze_transformer_layers=False,
        feature_type="raw",
        architecture="gru",
        local_rank=0
    ).to(cfg.device)

    ckpt_path = os.path.join(cfg.detection_model_dir, "best.pth")
    ckpt = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
    state = ckpt.get("model_state_dict") if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    det_model.load_state_dict(state)
    det_model.eval()

    # 2) real wav list
    wav_files = sorted(glob.glob(os.path.join(cfg.real_data_dir, "*.wav")))
    if args.smoke:
        wav_files = wav_files[:5]
    logger.info(f"Real wav files: {len(wav_files)}")

    # 3) preprocess segments (real(Detector) + json(train))
    segments = preprocess_with_mining_and_json(
        wav_files, [cfg.train_json], det_model, cfg.processed_data_dir, cfg, logger
    )
    real_segments = [s for s in segments if s.get("source", "real") == "real"]
    json_segments = [s for s in segments if s.get("source", "") == "json"]
    logger.info(f"Segments split: real={len(real_segments)}, json={len(json_segments)}")

    # 4) LOGO-CV
    X_real = np.array(real_segments, dtype=object)
    groups_real = np.array([s["subject_id"] for s in real_segments])
    logo = LeaveOneGroupOut()

    # --- 集計用変数 ---
    # Micro用: 全foldの正解・予測を蓄積 (Stage2)
    all_s2_true, all_s2_pred = [], []
    # Micro用: 全foldのカウントを蓄積 (Stage3)
    micro_s3_tp = {"Water": 0, "Others": 0}
    micro_s3_sysout = {"Water": 0, "Others": 0}
    micro_s3_truecnt = {"Water": 0, "Others": 0}

    # Macro用: 各foldの指標をリストで保持
    # Stage2: 各foldの [Water_P, Water_R, Water_F1, Others_P, Others_R, Others_F1]
    s2_fold_metrics = [] 
    # Stage3: 各foldの [Water_P, Water_R, Water_F1, Others_P, Others_R, Others_F1]
    s3_fold_metrics = []

    logger.info("\n" + "="*60)
    logger.info("Starting Combined 3-Class CV (Real subjects only; JSON train only)")
    logger.info("="*60)

    for fold, (train_idx, test_idx) in enumerate(logo.split(X_real, groups=groups_real)):
        if args.smoke and fold > 0:
            break

        test_subj = groups_real[test_idx][0]
        train_segs = X_real[train_idx].tolist() + json_segments
        val_segs = X_real[test_idx].tolist()

        labels = [s["label"] for s in train_segs]
        cnt = Counter(labels)
        total = len(labels)
        w0 = total / (3 * cnt.get(0, 1))
        w1 = total / (3 * cnt.get(1, 1))
        w2 = total / (3 * cnt.get(2, 1))
        weights = torch.tensor([w0, w1, w2], dtype=torch.float32).to(cfg.device)
        logger.info(f"[Fold {fold+1}] Weights: Food={w0:.2f}, Water={w1:.2f}, Noise={w2:.2f} | test_subj={test_subj}")

        train_ds = SwallowDataset(train_segs, cfg, "train")
        val_ds = SwallowDataset(val_segs, cfg, "val")
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        val_dl = torch.utils.data.DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

        model = WavLMClassifier(num_classes=3).to(cfg.device)
        head_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(head_params, lr=cfg.lr_head, weight_decay=1e-4)

        try:
            from transformers import get_linear_schedule_with_warmup
            steps = len(train_dl) * cfg.max_epochs
            warmup = int(steps * 0.1)
            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=steps)
            use_scheduler = True
        except Exception:
            scheduler = None
            use_scheduler = False

        loss_fn = nn.CrossEntropyLoss(weight=weights)
        best_loss = float("inf")
        patience = 0
        best_path = os.path.join(cfg.output_dir, f"best_fold{fold+1}.pth")

        for ep in range(cfg.max_epochs):
            model.train()
            tr_sum = 0.0
            
            for x, y in train_dl:
                x, y = x.to(cfg.device), y.to(cfg.device)
                optimizer.zero_grad()
                
                if random.random() < cfg.mixup_prob:
                    mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=cfg.mixup_alpha, device=cfg.device)
                    out = model(mixed_x)
                    loss = mixup_criterion(loss_fn, out, y_a, y_b, lam)
                else:
                    out = model(x)
                    loss = loss_fn(out, y)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if use_scheduler and scheduler is not None:
                    scheduler.step()
                tr_sum += float(loss.item())
            
            tr_loss = tr_sum / max(1, len(train_dl))

            model.eval()
            va_sum = 0.0
            preds, targs = [], []
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(cfg.device), y.to(cfg.device)
                    out = model(x)
                    vloss = loss_fn(out, y)
                    va_sum += float(vloss.item())
                    preds.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())
                    targs.extend(y.cpu().numpy().tolist())
            va_loss = va_sum / max(1, len(val_dl))
            _, _, f, _ = precision_recall_fscore_support(targs, preds, average=None, zero_division=0)
            water_f1 = float(f[1]) if len(f) > 1 else 0.0

            if va_loss < best_loss:
                best_loss = va_loss
                patience = 0
                torch.save(model.state_dict(), best_path)
            else:
                patience += 1

            logger.info(f"[Fold {fold+1}] Ep {ep}: TrainLoss={tr_loss:.3f} | ValLoss={va_loss:.3f} (Best {best_loss:.3f}) | ValF1[Water]={water_f1:.2f}")

            if patience >= cfg.patience:
                logger.info(f"[Fold {fold+1}] Early stopping at ep {ep}")
                break

        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=cfg.device, weights_only=False))

        t_wavs = [f for f in wav_files if get_subject_id(f, cfg.subject_id_regex) == test_subj]
        if len(t_wavs) == 0:
            continue

        err_dir = os.path.join(cfg.output_dir, f"errors_fold{fold+1}") if not args.dump_errors_dir else os.path.join(args.dump_errors_dir, f"errors_fold{fold+1}")
        preds_dir = os.path.join(cfg.output_dir, f"predictions_fold{fold+1}_{test_subj}")

        # --- Evaluate Fold ---
        water_f1_s3, fold_stats, s2_data = print_final_evaluation_report_cascade(
            classifier=model,
            detector=det_model,
            test_files_real=t_wavs,
            cfg=cfg,
            iou_thr_stage1=cfg.iou_thr_stage1,
            iou_thr_stage3=cfg.iou_thr_stage3,
            dump_errors_dir=err_dir,
            max_errors_per_type=args.max_errors_per_type,
            error_pad_sec=args.error_pad_sec,
            prediction_dir=preds_dir,
        )

        # --- Aggregate Stage 2 (Classification) ---
        fold_s2_true, fold_s2_pred = s2_data
        all_s2_true.extend(fold_s2_true)
        all_s2_pred.extend(fold_s2_pred)
        
        # Calculate per-fold Stage 2 Metrics for Macro average
        # labels=[0,1] -> Others(0), Water(1)
        if len(fold_s2_true) > 0:
            p_s2, r_s2, f_s2, _ = precision_recall_fscore_support(fold_s2_true, fold_s2_pred, labels=[0, 1], zero_division=0)
            # 格納順: Water(idx=1), Others(idx=0)
            s2_fold_metrics.append({
                "Water": {"p": p_s2[1], "r": r_s2[1], "f": f_s2[1]},
                "Others": {"p": p_s2[0], "r": r_s2[0], "f": f_s2[0]}
            })
        else:
            # Stage1 TPなしの場合
            s2_fold_metrics.append({
                "Water": {"p": 0.0, "r": 0.0, "f": 0.0},
                "Others": {"p": 0.0, "r": 0.0, "f": 0.0}
            })

        # --- Aggregate Stage 3 (End-to-End) ---
        def _get_prf(tp, sys, true_cnt):
            p = tp / (sys + 1e-9)
            r = tp / (true_cnt + 1e-9)
            f = 2 * p * r / (p + r + 1e-9)
            return p, r, f

        # Accumulate Counts for Micro
        for cls in ["Water", "Others"]:
            micro_s3_tp[cls] += fold_stats[cls]["tp"]
            micro_s3_sysout[cls] += fold_stats[cls]["sysout"]
            micro_s3_truecnt[cls] += fold_stats[cls]["truecnt"]

        # Calculate per-fold Metrics for Macro
        s3_metrics_this_fold = {}
        for cls in ["Water", "Others"]:
            p, r, f = _get_prf(fold_stats[cls]["tp"], fold_stats[cls]["sysout"], fold_stats[cls]["truecnt"])
            s3_metrics_this_fold[cls] = {"p": p, "r": r, "f": f}
        s3_fold_metrics.append(s3_metrics_this_fold)

        logger.info(f"[Fold {fold+1}] Stage3 WaterF1={water_f1_s3:.4f}")
        del model; torch.cuda.empty_cache()

    # ==========================================
    # FINAL AGGREGATED REPORT (Micro & Macro)
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("FINAL AGGREGATED RESULTS (Across all Subjects)")
    logger.info("="*80)

    # --- Stage 2 Report ---
    logger.info("\n[Stage 2: Classification (Water vs Others) on Detected Events]")
    
    # Micro Calculation (Stage 2)
    s2_micro_res = precision_recall_fscore_support(all_s2_true, all_s2_pred, labels=[0, 1], zero_division=0)
    # s2_micro_res は (P_array, R_array, F_array, S_array) を返す。全体Microは average='micro' で出す
    p_micro_s2, r_micro_s2, f_micro_s2, _ = precision_recall_fscore_support(all_s2_true, all_s2_pred, average='micro', zero_division=0)
    
    logger.info("-" * 80)
    logger.info(f"{'Class':<10} | {'Micro P':<8} | {'Micro R':<8} | {'Micro F1':<8} || {'Macro P (Mean±Std)':<20} | {'Macro R':<20} | {'Macro F1':<20}")
    logger.info("-" * 80)

    for cls_name, cls_idx in [("Others", 0), ("Water", 1)]:
        # Micro for class
        p_mic = s2_micro_res[0][cls_idx]
        r_mic = s2_micro_res[1][cls_idx]
        f_mic = s2_micro_res[2][cls_idx]

        # Macro for class (Mean of folds)
        p_folds = [m[cls_name]["p"] for m in s2_fold_metrics]
        r_folds = [m[cls_name]["r"] for m in s2_fold_metrics]
        f_folds = [m[cls_name]["f"] for m in s2_fold_metrics]

        p_mac_str = f"{np.mean(p_folds):.3f}±{np.std(p_folds):.3f}"
        r_mac_str = f"{np.mean(r_folds):.3f}±{np.std(r_folds):.3f}"
        f_mac_str = f"{np.mean(f_folds):.3f}±{np.std(f_folds):.3f}"

        logger.info(f"{cls_name:<10} | {p_mic:.4f}   | {r_mic:.4f}   | {f_mic:.4f}   || {p_mac_str:<20} | {r_mac_str:<20} | {f_mac_str:<20}")
    
    logger.info("-" * 80)
    logger.info(f"Global Acc: {np.mean(np.array(all_s2_true) == np.array(all_s2_pred)):.4f}")


    # --- Stage 3 Report ---
    logger.info("\n[Stage 3: End-to-End Detection & Classification]")
    logger.info("-" * 80)
    logger.info(f"{'Class':<10} | {'Micro P':<8} | {'Micro R':<8} | {'Micro F1':<8} || {'Macro P (Mean±Std)':<20} | {'Macro R':<20} | {'Macro F1':<20}")
    logger.info("-" * 80)

    def _get_prf_val(tp, sys, true_cnt):
        p = tp / (sys + 1e-9)
        r = tp / (true_cnt + 1e-9)
        f = 2 * p * r / (p + r + 1e-9)
        return float(p), float(r), float(f)

    for cls_name in ["Others", "Water"]:
        # Micro
        p_mic, r_mic, f_mic = _get_prf_val(micro_s3_tp[cls_name], micro_s3_sysout[cls_name], micro_s3_truecnt[cls_name])

        # Macro (Mean of folds)
        p_folds = [m[cls_name]["p"] for m in s3_fold_metrics]
        r_folds = [m[cls_name]["r"] for m in s3_fold_metrics]
        f_folds = [m[cls_name]["f"] for m in s3_fold_metrics]

        p_mac_str = f"{np.mean(p_folds):.3f}±{np.std(p_folds):.3f}"
        r_mac_str = f"{np.mean(r_folds):.3f}±{np.std(r_folds):.3f}"
        f_mac_str = f"{np.mean(f_folds):.3f}±{np.std(f_folds):.3f}"

        logger.info(f"{cls_name:<10} | {p_mic:.4f}   | {r_mic:.4f}   | {f_mic:.4f}   || {p_mac_str:<20} | {r_mac_str:<20} | {f_mac_str:<20}")
    
    logger.info("-" * 80)

if __name__ == "__main__":
    main()