import os
import json
import random
import logging
import datetime
import numpy as np
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as F_audio  # 追加: Pitch Shift用

# ML Evaluation Metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Transformers (WavLM)
try:
    from transformers import WavLMModel
except ImportError:
    raise ImportError("Please install 'transformers' library: pip install transformers")

# ==========================================
# 1. Configuration
# ==========================================

class Config:
    # Paths
    base_dir: str = "."
    train_json: str = "./json/fit1/train.json"
    val_json: str = "./json/fit1/test.json"
    test_json: str = "./json/fit1/test.json"
    
    # 出力先をデータ拡張版として変更
    output_dir: str = "./experiments_outputs_water_wavlm_aug_heavy"  
    
    # Data Processing
    sample_rate: int = 16000
    target_sec: float = 2
    target_len: int = int(sample_rate * target_sec)
    num_classes: int = 2

    # Training Hyperparameters
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 15
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Learning Rate
    lr_wavlm: float = 5e-6

    # --- Data Augmentation Parameters (強化版) ---
    augment_prob: float = 0.6  # 適用確率
    
    # 1. Noise Injection
    noise_level: float = 0.005
    
    # 2. Gain Perturbation
    gain_min: float = 0.8
    gain_max: float = 1.2
    
    # 3. Time Shift (秒)
    shift_max_sec: float = 0.1
    
    # 4. Time Masking (秒)
    mask_max_sec: float = 0.1
    
    # 5. Pitch Shift (半音ステップ数)
    pitch_shift_steps: int = 2
    
    # Decision Threshold
    decision_threshold: float = 0.5 

def setup_logger(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(output_dir, f'wavlm_aug_exp_{timestamp}.log')
    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers: root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()]
    )
    return logging.getLogger(__name__)

def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

logger = setup_logger(Config.output_dir)

# ==========================================
# 2. Data Loading & Augmentation
# ==========================================

class SwallowDataset(Dataset):
    def __init__(self, segments: List[Dict], config: Config, mode="train"):
        self.segments = segments
        self.base_dir = Path(config.base_dir)
        self.sample_rate = config.sample_rate
        self.target_len = config.target_len
        self.mode = mode
        self.config = config

    def _augment(self, waveform):
        """
        5種類のデータ拡張を確率的に適用
        waveform: (1, samples)
        """
        # 1. Time Shift (時間シフト)
        # 嚥下タイミングを前後に少しずらす
        if random.random() < self.config.augment_prob:
            shift_sec = random.uniform(-self.config.shift_max_sec, self.config.shift_max_sec)
            shift_samples = int(shift_sec * self.sample_rate)
            # rollで回転シフト (端は反対側に回るが、微小なシフトなら許容)
            waveform = torch.roll(waveform, shifts=shift_samples, dims=1)

        # 3. Gaussian Noise (ガウスノイズ)
        # 背景雑音への耐性
        if random.random() < self.config.augment_prob:
            noise = torch.randn_like(waveform) * self.config.noise_level
            waveform += noise

        # 4. Gain Perturbation (音量変化)
        # マイク距離や声量の違いへの耐性
        if random.random() < self.config.augment_prob:
            gain = random.uniform(self.config.gain_min, self.config.gain_max)
            waveform *= gain

        # 5. Time Masking (時間マスキング)
        # 波形の一部を無音化し、局所的特徴への依存を防ぐ
        if random.random() < self.config.augment_prob:
            mask_len_sec = random.uniform(0.01, self.config.mask_max_sec)
            mask_len = int(mask_len_sec * self.sample_rate)
            total_len = waveform.shape[1]
            
            if mask_len < total_len:
                start_mask = random.randint(0, total_len - mask_len)
                waveform[:, start_mask : start_mask + mask_len] = 0.0

        return waveform

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        seg = self.segments[idx]
        wav_path = self.base_dir / seg["wav_path"]
        
        if not wav_path.exists():
            return torch.zeros(self.target_len), torch.tensor(seg["label"], dtype=torch.long)
        
        try:
            waveform, sr = torchaudio.load(wav_path)
            if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0, keepdim=True)
            if sr != self.sample_rate: waveform = T.Resample(sr, self.sample_rate)(waveform)

            # End-Anchored Strategy
            end_sec = seg["end"]
            end_idx_target = int(end_sec * self.sample_rate)
            start_idx_target = end_idx_target - self.target_len

            start_idx_read = max(0, start_idx_target)
            end_idx_read = min(waveform.shape[1], end_idx_target)

            if start_idx_read >= end_idx_read:
                wav_seg = torch.zeros(self.target_len)
            else:
                wav_seg = waveform[0, start_idx_read:end_idx_read]

            current_len = wav_seg.shape[0]
            missing_len = self.target_len - current_len

            if missing_len > 0:
                pad_left = start_idx_read - start_idx_target
                pad_right = missing_len - pad_left
                pad_left = max(0, pad_left)
                pad_right = max(0, pad_right)
                wav_seg = F.pad(wav_seg, (pad_left, pad_right), "constant", 0)

            if wav_seg.shape[0] != self.target_len:
                wav_seg = wav_seg[:self.target_len] if wav_seg.shape[0] > self.target_len \
                          else F.pad(wav_seg, (0, self.target_len - wav_seg.shape[0]), "constant", 0)

            # Apply Augmentation only in Training
            if self.mode == "train":
                # shape: (target_len,) -> (1, target_len) for augment functions
                wav_seg = wav_seg.unsqueeze(0) 
                wav_seg = self._augment(wav_seg)
                wav_seg = wav_seg.squeeze(0) # Back to (target_len,)

            return wav_seg, torch.tensor(seg["label"], dtype=torch.long)

        except Exception as e:
            return torch.zeros(self.target_len), torch.tensor(seg["label"], dtype=torch.long)

def load_swallow_segments(json_path: str) -> List[Dict]:
    path_obj = Path(json_path)
    if not path_obj.exists(): raise FileNotFoundError(f"JSON file not found: {json_path}")
    with path_obj.open("r", encoding="utf-8") as f: data = json.load(f)
    binary_map = {"water_swallowing": 1, "food_swallowing": 0, "saliva_swallowing": 0}
    segments = []
    for item in data:
        for key, label_val in binary_map.items():
            for (start, end) in item.get("timestamps", {},).get(key, []):
                segments.append({"wav_path": item["path"], "start": float(start), "end": float(end), "label": label_val})
    return segments

def calculate_class_weights(dataset: SwallowDataset) -> torch.Tensor:
    labels = [seg['label'] for seg in dataset.segments]
    count = Counter(labels)
    total = len(labels)
    n_classes = 2
    
    weight_0 = total / (n_classes * count.get(0, 1))
    weight_1 = total / (n_classes * count.get(1, 1))
    
    logger.info(f"Class Distribution: {dict(count)}")
    logger.info(f"Calculated Weights -> Class 0: {weight_0:.4f}, Class 1 (Target): {weight_1:.4f}")
    
    return torch.tensor([weight_0, weight_1], dtype=torch.float)

# ==========================================
# 3. Model: WavLM + Bi-GRU + Attention Pooling
# ==========================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha 
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean': return focal_loss.mean()
        elif self.reduction == 'sum': return focal_loss.sum()
        else: return focal_loss

class SelfAttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attention_weights = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        scores = self.attention_weights(x)
        weights = F.softmax(scores, dim=1)
        weighted = torch.sum(x * weights, dim=1)
        return weighted

class WavLMClassifier(nn.Module):
    def __init__(self, num_classes=2, hidden_dim=768):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        self.wavlm.feature_extractor._freeze_parameters()
        
        gru_hidden = 128
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        
        self.attention = SelfAttentionPooling(gru_hidden * 2)
        
        self.fc_head = nn.Sequential(
            nn.Linear(gru_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        outputs = self.wavlm(x)
        sequence_output = outputs.last_hidden_state
        
        self.gru.flatten_parameters()
        gru_out, _ = self.gru(sequence_output)
        
        context_vector = self.attention(gru_out)
        logits = self.fc_head(context_vector)
        return logits

# ==========================================
# 4. Training Engine
# ==========================================

def train_wavlm(train_loader, val_loader, test_loader, config, class_weights=None):
    logger.info(f"--- Training WavLM + Bi-GRU + Attention Model (Heavy Augmentation) ---")
    
    model = WavLMClassifier(config.num_classes).to(config.device)
    
    if class_weights is not None: 
        class_weights = class_weights.to(config.device)
    
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=config.lr_wavlm, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    save_path = os.path.join(config.output_dir, f"best_wavlm_aug_water_f1.pth")
    
    best_water_f1 = 0.0
    patience_counter = 0
    
    for epoch in range(config.max_epochs):
        model.train()
        train_loss = 0.0
        
        for wavs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            wavs, labels = wavs.to(config.device), labels.to(config.device)
            
            optimizer.zero_grad()
            out = model(wavs)
            loss = criterion(out, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item() * wavs.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for wavs, labels in val_loader:
                wavs, labels = wavs.to(config.device), labels.to(config.device)
                out = model(wavs)
                loss = criterion(out, labels)
                val_loss += loss.item() * wavs.size(0)
                
                probs = torch.softmax(out, dim=1)[:, 1]
                preds = (probs > config.decision_threshold).long()
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader.dataset)
        
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, zero_division=0)
        
        water_recall = recall[1] if len(recall) > 1 else 0.0
        water_prec = precision[1] if len(precision) > 1 else 0.0
        water_f1 = f1[1] if len(f1) > 1 else 0.0
        
        logger.info(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Val Water F1: {water_f1:.4f} (Recall: {water_recall:.4f}, Prec: {water_prec:.4f})")
        
        scheduler.step(water_f1)
        
        if water_f1 > best_water_f1:
            best_water_f1 = water_f1
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
            logger.info(f">>> New Best Water F1: {best_water_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                logger.info("Early stopping triggered.")
                break

    # Test
    logger.info("--- Testing with Best F1 Model ---")
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path))
    else:
        logger.warning("No best model saved. Testing with last epoch.")
        
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for wavs, labels in test_loader:
            wavs, labels = wavs.to(config.device), labels.to(config.device)
            out = model(wavs)
            probs = torch.softmax(out, dim=1)[:, 1]
            preds = (probs > config.decision_threshold).long()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return evaluate_metrics(all_labels, all_preds, "WavLM+Aug")

def evaluate_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    
    water_rec = recall[1] if len(recall) > 1 else 0.0
    water_prec = precision[1] if len(precision) > 1 else 0.0
    water_f1 = f1[1] if len(f1) > 1 else 0.0
    
    cm = confusion_matrix(y_true, y_pred)
    logger.info(f"[{model_name.upper()}] Test Acc: {acc:.4f} | Water F1: {water_f1:.4f} (Recall: {water_rec:.4f}, Prec: {water_prec:.4f})")
    logger.info(f"Confusion Matrix:\n{cm}")
    
    return {"Acc": acc, "WaterRecall": water_rec, "F1": water_f1, "Precision": water_prec}

# ==========================================
# 5. Main Execution
# ==========================================

if __name__ == "__main__":
    config = Config()
    seed_everything(config.seed)
    
    # Dataset Preparation
    train_ds = SwallowDataset(load_swallow_segments(config.train_json), config, mode="train")
    val_ds = SwallowDataset(load_swallow_segments(config.val_json), config, mode="val")
    test_ds = SwallowDataset(load_swallow_segments(config.test_json), config, mode="test")
    
    # Class Weights for Loss
    class_weights_loss = calculate_class_weights(train_ds) 
    
    # DataLoader (Shuffle enabled for training)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=2)
    
    # Run Training
    result = train_wavlm(train_loader, val_loader, test_loader, config, class_weights=class_weights_loss)

    print("\n" + "="*70)
    print(f"{'MODEL':<15} | {'ACC':<10} | {'WATER F1':<10} | {'RECALL':<10} | {'PRECISION':<10}")
    print("-" * 70)
    print(f"{'WavLM+Aug':<15} | {result['Acc']:.4f}      | {result['F1']:.4f}      | {result['WaterRecall']:.4f}      | {result['Precision']:.4f}")
    print("="*70)