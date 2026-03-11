# 自然な食事環境における液体嚥下音の自動検出

> **論文**: 塚越駿大, 西田昌史, 西村雅史, "自然な食事環境における液体嚥下音の自動検出," 情処研報 IPSJ 2026

## 概要

皮膚接触型マイクで収録した食行動音から、液体嚥下（水分摂取）を自動検出する手法を実装します。

本リポジトリでは以下の2手法を提供します。

- **E2Eベースライン**: WavLM-base-plus + GRU による End-to-End 識別
- **2段階カスケード構成（提案手法）**: 嚥下区間検出 → 液体嚥下分類の2段階処理

---

## ファイル構成

```
.
├── models.py                      # EventDetector モデル定義 (WavLM + GRU/LSTM/FC等)
├── data_utils.py                  # データセットクラス・コレート関数
├── training.py                    # 学習・評価ループ
├── metrics.py                     # イベントベース評価指標 (IoU, F1等)
├── exp_config.py                  # 基本設定・実験定義
├── ddp_utils.py                   # 分散学習ユーティリティ
├── inference.py                   # 推論・テスト関数
├── inference_wav.py               # WAVファイル推論スクリプト
├── inference_casucade_wav.py      # カスケード推論スクリプト (提案手法 推論)
├── main_runner.py                 # 実験実行メインスクリプト
├── main_runner_crossvad.py        # 被験者独立交差検証メインスクリプト
├── swallowing_class_experiment.py # 第2段階: 液体嚥下分類実験 (基本版)
├── swallowing_class_experiment_close.py  # 第2段階: 液体嚥下分類実験 (論文版)
├── swallowing_analysis.py         # 評価・分析スクリプト
├── evaluate_from_expriment_dir.py # 実験結果ディレクトリからの評価スクリプト
├── config_FT_real.json            # 実験設定ファイル
├── requirements.txt               # 依存パッケージ
└── prepare/
    └── combined.py                # 音声ファイル結合スクリプト
```

---

## 環境構築

### 必要条件

- Python 3.9 以上
- CUDA 対応 GPU（推奨）
- conda または venv

### インストール手順

```bash
# 1. リポジトリをクローン
git clone https://github.com/tsukagoshi56/liquid_swallowing_segmentation.git
cd liquid_swallowing_segmentation

# 2. 仮想環境の作成（conda の場合）
conda create -n swallow python=3.10
conda activate swallow

# 3. PyTorch のインストール（CUDA バージョンに合わせて変更してください）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. その他の依存パッケージをインストール
pip install -r requirements.txt
```

---

## データ準備

### データセット構成

本研究では2種類のデータを使用します。

| データ種別 | 被験者数 | 収録時間 | 用途 |
|-----------|---------|---------|------|
| 実環境データ | 6名 | 2.11時間 | 学習・評価 |
| 管理環境データ | 32名 | 8.73時間 | 学習のみ |

収録内容：
- **実環境データ**: ピザ, りんご, クラッカーの摂食および水の摂取（3名1組で同時収録）
- **管理環境データ**: キャベツ, クラッカー, ガムの摂食および水の摂取（個別収録）

### ラベルフォーマット

アノテーションファイルはタブ区切りのテキスト形式です。

```
# format: start_time[s] \t end_time[s] \t label
0.523456    1.234567    w_sw      # 液体嚥下 (water_swallowing)
2.345678    3.456789    f_sw      # 固形物嚥下 (food_swallowing)
5.678901    6.789012    s_sw      # 空嚥下 (saliva_swallowing)
```

ラベル対応表：

| ラベル文字列 | 内容 |
|------------|------|
| `w_sw`, `water_swallowing` | 液体嚥下 |
| `f_sw`, `food_swallowing` | 固形物嚥下 |
| `s_sw`, `saliva_swallowing` | 空嚥下 |

### JSONファイルの準備

学習・評価には JSON 形式のアノテーションファイルが必要です。

```json
[
  {
    "path": "/path/to/audio_M03_w20.wav",
    "timestamps": {
      "water_swallowing": [[0.52, 1.23], [5.67, 6.78]],
      "food_swallowing": [[2.34, 3.45]],
      "others": []
    }
  }
]
```

被験者独立交差検証（Leave-One-Subject-Out）用のフォールデータは `json/cv_folds/` に配置します。

```
json/
└── cv_folds/
    ├── train_M03.json
    ├── valid_M03.json
    ├── test_M03.json
    ├── train_M04.json
    ...
```

ファイル命名規則: `{train|valid|test}_{被験者ID}.json`

### 音声ファイルの前処理

音声ファイルのサンプリングレートを 16kHz に統一してください。

```bash
# 複数チャンネルの場合はモノラルに変換（例: 4ch → 1ch）
# torchaudio を使ってリサンプリング
python - << 'EOF'
import torchaudio
wav, sr = torchaudio.load("input.wav")
if sr != 16000:
    wav = torchaudio.transforms.Resample(sr, 16000)(wav)
wav = wav.mean(dim=0, keepdim=True)  # モノラル化
torchaudio.save("output.wav", wav, 16000)
EOF
```

---

## 実験の実行

### 1. E2E ベースライン（第2章）

WavLM-base-plus + GRU によるエンドツーエンド識別を実行します。

#### 設定ファイルの編集

`config_FT_real.json` を編集してデータパスを設定してください。

```json
{
  "base_config": {
    "train_json": "/path/to/json/cv_folds/train_M03.json",
    "val_json":   "/path/to/json/cv_folds/valid_M03.json",
    "test_json":  "/path/to/json/cv_folds/test_M03.json",
    "base_save_dir": "./results_e2e",
    "classes": ["water_swallowing", "food_swallowing", "others"],
    "sr": 16000,
    "ssl_hop_length": 320,
    "batch_size": 4,
    "num_epochs": 150,
    "lr": 1e-5,
    "early_stopping_patience": 30
  },
  "experiments": {
    "e2e": {
      "name": "WavLM-base-plus-GRU",
      "ssl_model_name": "microsoft/wavlm-base-plus",
      "feature_type": "raw",
      "architecture": "gru"
    }
  }
}
```

#### 被験者独立交差検証の実行

```bash
# 単一GPU
python main_runner_crossvad.py --config config_FT_real.json --crossvalidation

# 複数GPU（DDP）
torchrun --nproc_per_node=2 main_runner_crossvad.py \
    --config config_FT_real.json --crossvalidation

# 推論のみ（学習済みモデルを使用）
python main_runner_crossvad.py --config config_FT_real.json \
    --crossvalidation --test
```

---

### 2. 第1段階: 嚥下区間検出（カスケード構成）

カスケード構成の第1段階として、嚥下区間検出モデルを学習します。
このモデルは2クラス分類（嚥下 vs その他）として学習し、後の液体嚥下分類の前処理に使用します。

```bash
# 第1段階モデルの学習（2クラス: 嚥下 vs その他）
# config の classes を ["swallowing", "others"] に設定して実行
python main_runner_crossvad.py --config config_stage1.json --crossvalidation
```

#### `config_stage1.json` の例

```json
{
  "base_config": {
    "classes": ["swallowing", "others"],
    "base_save_dir": "./results_stage1",
    "sr": 16000,
    "ssl_hop_length": 320,
    "batch_size": 4,
    "num_epochs": 150,
    "lr": 1e-5,
    "early_stopping_patience": 30
  },
  "experiments": {
    "stage1": {
      "name": "WavLM-GRU-swallowing-detection",
      "ssl_model_name": "microsoft/wavlm-base-plus",
      "feature_type": "raw",
      "architecture": "gru"
    }
  }
}
```

---

### 3. 第2段階: 液体嚥下分類（カスケード構成）

第1段階で抽出したセグメントを用いて液体嚥下分類器を学習します。
`swallowing_class_experiment_close.py` が論文に対応するメインスクリプトです。

```python
# swallowing_class_experiment_close.py 内の Config を編集
@dataclass
class Config:
    real_data_dir: str = "/path/to/test_data"          # 実環境データの正解ラベルフォルダ
    train_json: str = "./json/eat_combined.json"        # 管理環境+実環境 学習データ JSON
    processed_data_dir: str = "./processed_cache_3class"
    output_dir: str = "./cv_results"
    detection_model_dir: str = "./results_stage1/WavLM-GRU-swallowing-detection"

    # 分類器パラメータ
    num_classes: int = 3   # 0:Food, 1:Water, 2:Noise
    batch_size: int = 64
    max_epochs: int = 500
    patience: int = 30
    lr_head: float = 1e-4
```

```bash
# 第2段階: 液体嚥下分類実験の実行
python swallowing_class_experiment_close.py
```

このスクリプトは以下の処理を実行します。

1. 第1段階検出モデルによるセグメント抽出（検出閾値を下げてノイズも含める）
2. 抽出セグメントへのラベル付与（液体嚥下 / その他嚥下 / ノイズ）
3. WavLM + Attention Pooling + FC による分類器の学習（被験者独立交差検証）
4. 各フォールでの評価結果の出力

---

### 4. カスケード推論（学習済みモデル使用）

```bash
python inference_casucade_wav.py \
    --detector_model ./results_stage1/WavLM-GRU-swallowing-detection/best_model_state.pth \
    --classifier_model ./cv_results/classifier_M03/best.pth \
    --input_wav /path/to/input.wav \
    --output_dir ./output
```

---

## 評価

### 評価指標

- **Precision / Recall / F1-score**: イベントベース評価
- **IoU 閾値**: 0.3 以上の重なりを正検出とする
- **評価方法**: 被験者独立交差検証（Leave-One-Subject-Out）

### 評価スクリプトの実行

```bash
# カスケード構成の評価（3段階評価）
python swallowing_analysis.py

# 実験ディレクトリからの評価
python evaluate_from_expriment_dir.py \
    --results_dir ./cv_results \
    --gt_dir /path/to/test_data
```

`swallowing_analysis.py` 内の `EvalConfig` を編集して結果ディレクトリを指定してください。

```python
@dataclass
class EvalConfig:
    results_root: str = "./cv_results"          # 推論結果フォルダ
    real_data_dir: str = "/path/to/test_data"   # 正解ラベルフォルダ
    iou_thr_stage1: float = 0.00001             # 第1段階 IoU 閾値
    iou_thr_stage3: float = 0.3                 # エンドツーエンド IoU 閾値
```

---

## 実験結果（論文より）

### 表1: E2E 構成とカスケード構成の比較

| 手法 | Precision | Recall | F1-score |
|------|-----------|--------|----------|
| E2E 構成（ベースライン） | - | - | 0.719 |
| 2段階カスケード構成（提案） | - | - | **0.759** |

### 表2: カスケード構成の段階別性能

| 段階 | 評価対象 | F1-score |
|------|---------|---------|
| 第1段階 | 嚥下検出 | 0.917 |
| 第2段階 | 液体嚥下分類（正しく検出された嚥下に対して） | 0.800 |

### 表3: 液体嚥下と予測されたセグメントの内訳

| 実際のイベント | 割合 |
|--------------|------|
| 液体嚥下（正解） | 77.6% |
| 固形物嚥下 | 11.2% |
| 空嚥下 | 11.2% |
| ノイズ | わずか |

---

## アーキテクチャ詳細

### E2E ベースライン（WavLM + GRU）

```
音声波形 → WavLM-base-plus（SSL特徴抽出）→ 線形射影(768→256) → BiGRU(256→256) → 線形出力層 → クラス確率
```

- 入力: 16kHz 生波形
- SSL モデル: `microsoft/wavlm-base-plus`
- バックエンド: Bidirectional GRU（hidden=128, 2層）
- 出力: フレームごとのクラス確率（water_swallowing / food_swallowing / others）

### 提案手法: 第2段階分類器（WavLM + Attention Pooling）

```
嚥下セグメント → WavLM-base-plus → BiGRU(768→256) → Attention Pooling → FC → クラス確率
```

- 入力: 第1段階で抽出した嚥下セグメント（1秒固定）
- 出力: 3クラス（Water / Food / Noise）

---

## モデルのハイパーパラメータ

| パラメータ | 値 |
|-----------|---|
| サンプリングレート | 16,000 Hz |
| フレームシフト | 320 サンプル (20ms) |
| SSL モデル | microsoft/wavlm-base-plus |
| オプティマイザ | Adam |
| 学習率 | 1e-5 |
| バッチサイズ | 4 |
| エポック数 | 150（早期終了: 30エポック） |
| IoU 閾値（評価） | 0.3 |

---

## 謝辞

本研究の一部は JSPS 科研費 18H03260, 21K18305 の助成を受けました。

---

## 参考文献

1. A. M. El-Sharkawy et al., "The pathophysiology of fluid and electrolyte balance in the older adult surgical patient," *Clinical Nutrition*, vol. 33, no. 1, pp. 6–13, 2014.
2. K. R. Chou et al., "A comprehensive assessment of oral health, swallowing difficulty, and nutritional status in older nursing home residents," *Scientific Reports*, vol. 13, no. 1, Art. no. 19914, 2023.
3. T. Tsukagoshi et al., "Swallowing sound segmentation using self-supervised learning-Based features," *Proc. GCCE*, pp. 770–772, 2025.
4. Y. Khalifa et al., "Autonomous swallow segment extraction using deep learning in neck-sensor vibratory signals from patients with dysphagia," *IEEE Journal of Biomedical and Health Informatics*, vol. 27, no. 2, pp. 956–967, Feb 2023.
5. S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, 16(6), pp. 1505–1518, 2022.
