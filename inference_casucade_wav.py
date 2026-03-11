import os
import math
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from pathlib import Path
from typing import List, Dict
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# ==========================================
# 0. 依存関係のインポート
# ==========================================
# models.py, metrics.py が同じディレクトリにあることを前提としています
try:
    from models import EventDetector
    from metrics import model_output_to_intervals
    from transformers import WavLMModel
except ImportError as e:
    print(f"Error: 必要なモジュールが見つかりません (models.py, metrics.py, transformers等)。\n{e}")
    exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

# ==========================================
# 1. 分類モデルの定義 (修正版: Attention次元対応)
# ==========================================

class ClassifierConfig:
    sample_rate: int = 16000
    target_sec: float = 1
    target_len: int = int(sample_rate * target_sec)
    num_classes: int = 2
    
    gru_hidden: int = 128   # BiGRU出力 = 256
    head_hidden: int = 64   # 分類ヘッド中間層
    attn_internal: int = 128 # Attention内部次元 (ここが今回の修正点)
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class Attention(nn.Module):
    def __init__(self, input_dim, internal_dim):
        super(Attention, self).__init__()
        # Checkpoint: weight shape [128, 256] -> Linear(256, 128)
        self.attention_weights = nn.Sequential(
            nn.Linear(input_dim, internal_dim), # 0: 圧縮
            nn.Tanh(),                          # 1
            nn.Linear(internal_dim, 1)          # 2: スカラー化
        )

    def forward(self, x):
        # x: [batch, time, input_dim]
        # weights: [batch, time, 1]
        weights = self.attention_weights(x)
        weights = torch.softmax(weights, dim=1)
        
        # Weighted Sum: [batch, input_dim]
        out = torch.sum(x * weights, dim=1)
        return out

class WavLMClassifier(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = ClassifierConfig()

        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        self.wavlm.feature_extractor._freeze_parameters()
        
        # 1. Bi-GRU (Output dim = 128 * 2 = 256)
        self.gru = nn.GRU(
            input_size=768, 
            hidden_size=config.gru_hidden,
            num_layers=2, 
            batch_first=True, 
            bidirectional=True
        )
        
        gru_out_dim = config.gru_hidden * 2
        
        # 2. Attention Pooling (256 -> 128 -> 1)
        self.attention = Attention(
            input_dim=gru_out_dim,       # 256
            internal_dim=config.attn_internal # 128
        )
        
        # 3. MLP Head (Input 256 -> Hidden 64 -> Output 2)
        self.fc_head = nn.Sequential(
            nn.Linear(gru_out_dim, config.head_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.head_hidden, config.num_classes)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
            
        outputs = self.wavlm(x)
        x = outputs.last_hidden_state # [B, T, 768]
        
        x, _ = self.gru(x)            # [B, T, 256]
        
        x = self.attention(x)         # [B, 256] (Weighted Sum)
        
        return self.fc_head(x)        # [B, 2]

class WavLMClassifierBackboneOnly(nn.Module):
    """
    Compatibility model for checkpoints trained with
    - backbone: WavLMModel (stored under 'backbone.')
    - no GRU
    - attention: nn.Sequential (attn.*)
    - head: nn.Sequential (head.*)
    """
    def __init__(self, num_classes=2, attn_dim=128, head_hidden=128, model_name="microsoft/wavlm-base-plus"):
        super().__init__()
        self.backbone = WavLMModel.from_pretrained(model_name)
        # 互換チェックポイント側は特徴抽出器のみfreezeしていた想定
        self.backbone.feature_extractor._freeze_parameters()

        hidden_dim = self.backbone.config.hidden_size
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        h = self.backbone(x).last_hidden_state  # (B, T, H)
        w = torch.softmax(self.attn(h), dim=1)
        h = torch.sum(h * w, dim=1)
        return self.head(h)

def load_classifier(checkpoint_path, config):
    logger.info(f"Loading Classifier from: {checkpoint_path}")
    raw = torch.load(checkpoint_path, map_location=config.device)
    if isinstance(raw, dict) and any(k in raw for k in ("model_state_dict", "state_dict")):
        state_dict = raw.get("model_state_dict") or raw.get("state_dict")
    else:
        state_dict = raw

    uses_backbone_prefix = any(k.startswith("backbone.") for k in state_dict.keys())
    has_gru_weights = any(k.startswith("gru.") for k in state_dict.keys())

    if uses_backbone_prefix and not has_gru_weights:
        # 推論用互換モデル（GRUなし）
        attn_dim = state_dict["attn.0.weight"].shape[0] if "attn.0.weight" in state_dict else 128
        head_hidden = state_dict.get("head.0.weight", torch.empty(0, 0)).shape[0] if "head.0.weight" in state_dict else 128
        num_classes = state_dict.get("head.3.weight", torch.empty(0, 0)).shape[0] if "head.3.weight" in state_dict else config.num_classes
        model = WavLMClassifierBackboneOnly(
            num_classes=num_classes,
            attn_dim=attn_dim,
            head_hidden=head_hidden,
            model_name="microsoft/wavlm-base-plus",
        )
    else:
        # 既存のBi-GRU + Attention構成
        model = WavLMClassifier(config=config)

    # DDPのmodule.プレフィックスがあれば外す
    cleaned_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    try:
        model.load_state_dict(cleaned_state_dict, strict=True)
    except RuntimeError as e:
        logger.error("\n[Error] 分類器のロードに失敗しました。チェックポイントとモデル構成の食い違いが原因の可能性があります。")
        logger.error(f"詳細: {e}")
        raise e

    model.to(config.device)
    model.eval()
    return model

# ==========================================
# 2. ヘルパー関数
# ==========================================

def crop_audio_end_anchored(waveform, sample_rate, end_time_sec, target_len_samples):
    """
    検出された終了時刻(end_time_sec)を基準に、
    そこから過去1秒分(target_len_samples)を切り出す
    """
    end_idx = int(end_time_sec * sample_rate)
    start_idx = end_idx - target_len_samples
    total_len = waveform.shape[1]
    
    read_start = max(0, start_idx)
    read_end = min(total_len, end_idx)
    
    if read_start >= read_end:
        return torch.zeros(1, target_len_samples)

    wav_seg = waveform[:, read_start:read_end]
    
    # パディング処理
    current_len = wav_seg.shape[1]
    missing_len = target_len_samples - current_len
    
    if missing_len > 0:
        pad_left = read_start - start_idx
        pad_right = missing_len - pad_left
        wav_seg = F.pad(wav_seg, (max(0, pad_left), max(0, pad_right)), "constant", 0)
        
    if wav_seg.shape[1] != target_len_samples:
        wav_seg = wav_seg[:, :target_len_samples]
    
    return wav_seg

def get_ground_truth_events(txt_path):
    """正解ラベル(TXT)の読み込み"""
    events = []
    if not Path(txt_path).exists():
        return events
        
    # 1: Water, 0: Others
    label_map = {
        "w_sw": 1, "water_swallowing": 1,
        "f_sw": 0, "food_swallowing": 0,
        "s_sw": 0, "saliva_swallowing": 0
    }
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                label_str = parts[2]
                if label_str in label_map:
                    events.append({
                        "start": float(parts[0]),
                        "end": float(parts[1]),
                        "class_id": label_map[label_str],
                        "raw": label_str
                    })
    return events

def check_iou_match(pred_interval, gt_events, iou_thresh=0.3):
    """予測区間と正解区間のIoUマッチング"""
    p_start, p_end = pred_interval
    best_iou = 0.0
    best_match = None
    
    for gt in gt_events:
        inter_len = max(0, min(p_end, gt["end"]) - max(p_start, gt["start"]))
        union_len = (p_end - p_start) + (gt["end"] - gt["start"]) - inter_len
        
        if union_len > 0:
            iou = inter_len / union_len
            if iou > best_iou:
                best_iou = iou
                best_match = gt

    if best_iou >= iou_thresh:
        return best_match
    return None

# ==========================================
# 3. カスケード評価ロジック (Stage 1, 2, 3)
# ==========================================

def run_cascade_evaluation(
    wav_files: List[str],
    detector: nn.Module,
    classifier: nn.Module,
    det_config: dict,
    cls_config: ClassifierConfig,
    iou_threshold: float = 0.1,
    prediction_output_dir: str = None
):
    print(f"\n{'='*60}")
    print(f"Starting Full Cascade Evaluation on {len(wav_files)} files")
    print(f"{'='*60}")

    detector.eval()
    classifier.eval()
    
    # 設定値
    sr = det_config["sr"]
    hop_len = det_config["ssl_hop_length"]
    hop_sec = hop_len / sr
    target_len_samples = cls_config.target_len
    
    # スライディングウィンドウ設定 (メモリ対策)
    chunk_sec = 10.0
    overlap_sec = 2.0
    chunk_samples = int(chunk_sec * sr)
    step_samples = int((chunk_sec - overlap_sec) * sr)

    # --- 集計用変数 ---
    
    # Stage 1: Detection (Localization)
    total_gt_swallows = 0     # 正解の総数
    stage1_tp_count = 0       # 正しく位置を検出できた数
    total_system_detections = 0 # システムが検出した総数 (Precision分母)

    # Stage 2: Classification (Identification on TP)
    y_true_matched = []
    y_pred_matched = []

    # Stage 3: End-to-End
    # 0: Others, 1: Water
    e2e_stats = {
        0: {"tp": 0, "n_sys": 0, "n_gt": 0}, 
        1: {"tp": 0, "n_sys": 0, "n_gt": 0}
    }

    out_dir = Path(prediction_output_dir) if prediction_output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for wav_path in wav_files:
            wav_path_obj = Path(wav_path)
            txt_path = wav_path_obj.with_suffix('.txt')
            if not txt_path.exists():
                logger.warning(f"Label file not found: {wav_path_obj.name} (skipping evaluation, inference only)")

            # --- A. 音声ロード ---
            try:
                waveform, original_sr = torchaudio.load(wav_path)
            except Exception as e:
                logger.error(f"Failed to load {wav_path}: {e}")
                continue

            if original_sr != sr:
                waveform = T.Resample(original_sr, sr)(waveform)
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            waveform_squeezed = waveform.squeeze(0) # (samples,)
            total_samples = waveform_squeezed.shape[0]
            if total_samples == 0: continue

            # --- B. 検出 (Sliding Window Detection) ---
            num_frames = math.ceil(total_samples / hop_len)
            num_classes = len(det_config["classes"])
            global_probs = torch.zeros((num_classes, num_frames), device='cpu')
            
            num_chunks = math.ceil(max(0, total_samples - chunk_samples) / step_samples) + 1
            
            for i in range(num_chunks):
                start = i * step_samples
                end = min(start + chunk_samples, total_samples)
                if end - start < hop_len: break
                
                chunk_wav = waveform_squeezed[start:end]
                input_tensor = chunk_wav.unsqueeze(0).to(det_config["device"])
                
                logits = detector(input_tensor)
                probs = torch.softmax(logits[0], dim=0).cpu()
                
                start_frame = start // hop_len
                valid_len = min(probs.shape[1], num_frames - start_frame)
                
                # Max merge
                current_val = global_probs[:, start_frame : start_frame + valid_len]
                new_val = probs[:, :valid_len]
                global_probs[:, start_frame : start_frame + valid_len] = torch.maximum(current_val, new_val)
                
            # 区間抽出
            detected_intervals_dict = model_output_to_intervals(
                global_probs, det_config["threshold"], hop_sec, det_config["classes"]
            )
            
            # 'sw' (swallowing) クラスのみを対象にする
            pred_intervals = []
            target_labels = ['sw', 'swallowing']
            for label, intervals in detected_intervals_dict.items():
                if label in target_labels:
                    pred_intervals.extend(intervals)
            pred_intervals.sort(key=lambda x: x[0])
            total_system_detections += len(pred_intervals)

            # --- C. GTロード ---
            gt_events = get_ground_truth_events(str(txt_path))
            total_gt_swallows += len(gt_events)
            
            # End-to-End Recall用分母 (n_gt) を更新
            for gt in gt_events:
                if gt["class_id"] in e2e_stats:
                    e2e_stats[gt["class_id"]]["n_gt"] += 1

            # --- D. 分類 & マッチング (Classification & Matching) ---
            matched_gt_indices = set()
            
            # 検出されたすべての区間について処理
            file_predictions = []
            for (p_start, p_end) in pred_intervals:
                
                # 1. まず分類を実行 (Crop -> Classify)
                wav_crop = crop_audio_end_anchored(waveform, cls_config.sample_rate, p_end, target_len_samples)
                wav_crop = wav_crop.to(cls_config.device)
                cls_logits = classifier(wav_crop)
                pred_cls_idx = torch.argmax(cls_logits, dim=1).item()
                # 3クラスモデルの場合も Water=1 それ以外=0 に畳み込み
                pred_bin = 1 if pred_cls_idx == 1 else 0
                pred_label = "water" if pred_bin == 1 else "others"
                
                # End-to-End Precision用分母 (n_sys) を更新
                if pred_bin in e2e_stats:
                    e2e_stats[pred_bin]["n_sys"] += 1

                # 2. GTとのIoUチェック
                match = check_iou_match((p_start, p_end), gt_events, iou_thresh=iou_threshold)
                
                if match:
                    gt_idx = gt_events.index(match)
                    
                    # 二重計上防止 (同一GTに複数検出が重なった場合、最初はTP、次はFP扱い)
                    if gt_idx not in matched_gt_indices:
                        matched_gt_indices.add(gt_idx)
                        gt_cls_idx = match["class_id"]
                        
                        # [Stage 1] Detection TP
                        stage1_tp_count += 1
                        
                        # [Stage 2] Classification Evaluation (on Matched)
                        y_true_matched.append(gt_cls_idx)
                        y_pred_matched.append(pred_bin)
                        
                        # [Stage 3] End-to-End TP (位置もクラスも正解)
                        if gt_cls_idx == pred_bin:
                            e2e_stats[gt_cls_idx]["tp"] += 1
                        # クラス間違いは、n_sysが増えることでPrecisionのペナルティになり、tpが増えないことでRecallのペナルティになる
                    else:
                        # 既にマッチ済みのGTに対する重複検出 -> FP扱い (Ghost)
                        pass
                else:
                    # マッチなし (Ghost/Noise) -> FP扱い
                    pass

                # 出力用に保持
                file_predictions.append((p_start, p_end, pred_label))

            # 推論結果をファイル出力
            if out_dir:
                out_path = out_dir / f"{wav_path_obj.stem}.txt"
                try:
                    with open(out_path, "w", encoding="utf-8") as f:
                        for s, e, lab in sorted(file_predictions, key=lambda x: x[0]):
                            f.write(f"{s:.4f}\t{e:.4f}\t{lab}\n")
                    logger.info(f"Wrote predictions -> {out_path}")
                except Exception as e:
                    logger.error(f"Failed to write predictions for {wav_path_obj.name}: {e}")

            logger.info(f"Processed: {wav_path_obj.name} | GT: {len(gt_events)} | SysDet: {len(pred_intervals)}")

    # ==========================================
    # 4. レポート出力
    # ==========================================
    print("\n" + "="*60)
    print("FINAL EVALUATION REPORT")
    print("="*60)

    # --- Stage 1: Detection Performance ---
    print("\n[Stage 1] Detection Performance (Localization Only)")
    print("  * 嚥下区間を正しく捉えられたか (水かその他かは不問)")
    det_recall = stage1_tp_count / total_gt_swallows if total_gt_swallows > 0 else 0
    det_precision = stage1_tp_count / total_system_detections if total_system_detections > 0 else 0
    det_f1 = 2 * det_precision * det_recall / (det_precision + det_recall) if (det_precision + det_recall) > 0 else 0
    
    print(f"  Recall    : {det_recall:.4f} ({stage1_tp_count}/{total_gt_swallows})")
    print(f"  Precision : {det_precision:.4f} ({stage1_tp_count}/{total_system_detections})")
    print(f"  F1-Score  : {det_f1:.4f}")

    # --- Stage 2: Classification Performance ---
    print("\n[Stage 2] Classification Performance (On Detected Intervals)")
    print("  * 正しく検出できた区間(TP)に対して、水か否かを正しく判定できたか")
    if y_true_matched:
        cls_acc = accuracy_score(y_true_matched, y_pred_matched)
        print(f"  Accuracy  : {cls_acc:.4f} ({len(y_true_matched)} samples)")
        print("\n  Confusion Matrix (Rows=True, Cols=Pred) [0=Others, 1=Water]:")
        print(confusion_matrix(y_true_matched, y_pred_matched, labels=[0, 1]))
        print("\n  Classification Report:")
        print(classification_report(y_true_matched, y_pred_matched, target_names=["Others", "Water"], digits=4))
    else:
        print("  No detected intervals matched ground truth.")

    # --- Stage 3: End-to-End Performance ---
    print("\n[Stage 3] End-to-End System Performance")
    print("  * 過検出(Ghost)や分類ミスを含めたシステム全体の性能")
    print("  * Precision = (正しく通知できた数) / (システムが通知した総数)")
    print("  * Recall    = (正しく通知できた数) / (実際に起きた総数)")
    print("-" * 75)
    print(f"  {'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'SysOut':<8} | {'TrueCount':<8}")
    print("-" * 75)

    for cls_idx, label in [(1, "Water"), (0, "Others")]:
        stats = e2e_stats[cls_idx]
        tp = stats["tp"]
        n_sys = stats["n_sys"] # 分母: Precision (システム予測数)
        n_gt = stats["n_gt"]   # 分母: Recall (正解数)
        
        precision = tp / n_sys if n_sys > 0 else 0.0
        recall = tp / n_gt if n_gt > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        print(f"  {label:<10} | {precision:.4f}     | {recall:.4f}     | {f1:.4f}     | {n_sys:<8} | {n_gt:<8}")
    print("-" * 75)
    print("="*60)

if __name__ == "__main__":
    # --- パス設定 (ユーザー環境) ---
    DETECTION_MODEL_DIR = "./results_20251122_top/2class_swallowing_vs_others"
    CLASSIFIER_MODEL_PATH = "/home/tsukagoshitoshihiro/workspace/IPSJ2026/cv_results_comparison_20251221_072241/wavlm/best_fold1.pth"
    TEST_DATA_DIR = "/home/tsukagoshitoshihiro/workspace/IPSJ2026/sniff"
    PREDICTION_OUTPUT_DIR = "./output/cascade_predictions"
    
    # 検出モデル設定 (2クラス仕様に修正: sw, others)
    det_config = {
        "sr": 16000,
        "ssl_hop_length": 320,
        "threshold": 0.5,
        "classes": ["sw", "others"], # モデルの出力次元に合わせる
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "ssl_model_name": "microsoft/wavlm-base",
        "feature_type": "raw", 
        "architecture": "gru"
    }
    
    print("Loading Models...")
    
    # 1. Detection Model Load
    try:
        detector = EventDetector(
            config=det_config, 
            ssl_model_name=det_config["ssl_model_name"],
            freeze_feature_extractor=True,
            freeze_transformer_layers=False, # 必須引数
            feature_type=det_config["feature_type"],
            architecture=det_config["architecture"],
            local_rank=0 # 必須引数
        )
        
        det_ckpt_path = Path(DETECTION_MODEL_DIR) / "best.pth"
        if det_ckpt_path.exists():
            print(f"Loading detection weights from: {det_ckpt_path}")
            ckpt = torch.load(det_ckpt_path, map_location=det_config["device"])
            
            # state_dict取得
            if 'model_state_dict' in ckpt: s_dict = ckpt['model_state_dict']
            elif 'teacher_state_dict' in ckpt: s_dict = ckpt['teacher_state_dict']
            else: s_dict = ckpt
            
            # DDP prefix削除
            s_dict = {k.replace('module.', ''): v for k, v in s_dict.items()}
            
            detector.load_state_dict(s_dict)
            detector.to(det_config["device"])
            print("Detection model loaded.")
        else:
            print(f"Error: Detection checkpoint missing at {det_ckpt_path}")
            exit(1)
    except Exception as e:
        print(f"Error loading detection model: {e}")
        exit(1)

    # 2. Classification Model Load
    cls_config = ClassifierConfig()
    try:
        classifier = load_classifier(CLASSIFIER_MODEL_PATH, cls_config)
        print("Classification model loaded.")
    except Exception as e:
        print(f"Error loading classification model: {e}")
        exit(1)

    # --- 対象ファイル ---
    search_dir = Path(TEST_DATA_DIR)
    wav_files = sorted([str(p) for p in search_dir.glob("*.wav")])
    if not wav_files:
        print(f"No wav files found in {TEST_DATA_DIR}")
        exit(1)

    # --- 実行 ---
    run_cascade_evaluation(
        wav_files,
        detector,
        classifier,
        det_config,
        cls_config,
        prediction_output_dir=PREDICTION_OUTPUT_DIR
    )
