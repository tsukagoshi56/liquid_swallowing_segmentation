#!/usr/bin/env python3
import os
import math
import argparse
import torch
import torchaudio
import numpy as np
import json
from pathlib import Path
import logging
from exp_config import EPS, IOU_THRESHOLDS, LABEL_SHORT

# --- 基本設定と依存関係 ---
# 必要なモジュールをインポートします。
# BASE_CONFIG, LABEL_SHORT は exp_config.py からインポートすることを想定しています。
# models.py (EventDetector), metrics.py (model_output_to_intervals) も同様にアクセス可能である必要があります。

# --- ロガー設定 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

from models import EventDetector
from metrics import model_output_to_intervals, calculate_event_metrics

SCRIPT_DIR = Path(__file__).resolve().parent

def load_base_config_from_json(json_path_str: str) -> dict:
    """指定されたJSONファイルパスから基本設定を読み込む関数。"""
    # ファイルが見つからない場合やパースエラー時のフォールバック用デフォルト設定
    # スクリプトが依存する可能性のあるキーを含めておく
    default_fallback_config = {
        "sr": 16000,
        "ssl_hop_length": 320,
        "threshold": 0.5,
        "classes": ["unknown_event"], # LABEL_SHORT自動生成のために必要
        "feature_type": "raw",        # EventDetectorで必要
        "architecture": "gru",        # EventDetectorで必要
        "default_freeze_fe": False,
        "default_freeze_transformer": False, # JSONの例に合わせてFalseに
        "inference_chunk_sec": 10.0,  # run_inference_on_single_wavで必要
        "inference_overlap_sec": 3.0, # run_inference_on_single_wavで必要
        # 必要に応じて他のデフォルト値を追加
    }
    json_path = Path(json_path_str)
    if not json_path.is_file():
        logger.error(f"基本設定JSONファイルが見つかりません: {json_path}")
        logger.warning("デフォルトの基本設定を使用します。")
        return default_fallback_config.copy()
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        logger.info(f"基本設定を {json_path} から正常にロードしました。")
        # base_configセクションを取得
        if "base_config" in config_data:
            return config_data["base_config"]
        else:
            return config_data
    except json.JSONDecodeError as e:
        logger.error(f"基本設定JSONファイルの解析に失敗しました ({json_path}): {e}")
        logger.warning("デフォルトの基本設定を使用します。")
        return default_fallback_config.copy()
    except Exception as e:
        logger.error(f"基本設定ファイルの読み込み中に予期せぬエラーが発生しました ({json_path}): {e}")
        logger.warning("デフォルトの基本設定を使用します。")
        return default_fallback_config.copy()
BASE_CONFIG_JSON_FILE = SCRIPT_DIR / "config_FT_real.json"  # スクリプトからの相対パスを使用



# JSONファイルから基本設定をロード
BASE_CONFIG = load_base_config_from_json(BASE_CONFIG_JSON_FILE)


# --- 推論用設定 (ユーザーが変更する箇所) ---
# 学習済みモデルが保存されているベースディレクトリ
MODELS_BASE_DIR = SCRIPT_DIR / "results_cv_M10"  # 既定モデルディレクトリ

# 推論結果の出力先ディレクトリ
INFERENCE_OUTPUT_DIR = SCRIPT_DIR / "output" / "test_cv_M10"

# 推論対象のWAVファイルのパスリスト
# 例: AUDIO_FILES_TO_PROCESS = ["/path/to/audio1.wav", "/path/to/long_audio.wav"]
# exist_labelディレクトリから自動的にWAV/TXTペアを検出
EXIST_LABEL_DIR = Path("/home/tsukagoshitoshihiro/workspace/ICASSP/Semi_supervise/dataset/test_data") 

# 手動で指定したい場合は以下を使用
AUDIO_FILES_TO_PROCESS = [
    "/home/tsukagoshitoshihiro/workspace/ICASSP/Semi_supervise/dataset/test_data"
]

# 推論に使用する実験設定のリスト
# 'name' は MODELS_BASE_DIR 内のサブディレクトリ名と一致させる
EXPERIMENTS = [
            {
        "name": "3class_swallowing_vs_others",
        "ssl_model_name": "microsoft/wavlm-base",
        "feature_type": "raw",
        "architecture": "gru",
        "classes": ["water_swallowing", "food_swallowing", "others"],
        "base_dir": MODELS_BASE_DIR,
        "checkpoint_candidates": ["best.pth"],
        "prefer_teacher_state": True,          # Teacherの重みを優先的にロードするフラグ
        "teacher_state_key": "teacher_state_dict" # 辞書内のキー名
    },
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEFAULT_CHECKPOINT_CANDIDATES = [
    "best_teacher.pth",
    "best.pth",
    "latest_teacher.pth",
    "latest.pth",
]

CONFIG_METADATA_KEYS = {
    "name",
    "base_dir",
    "checkpoint_candidates",
    "checkpoint_filename",
    "checkpoint_path",
    "config_path",
    "prefer_teacher_state",
    "use_teacher_state",
    "teacher_state_key",
    "device_override",
}


def load_additional_config(config_path: Path) -> dict:
    """Load additional configuration from JSON if available."""
    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        logger.warning(f"追加の設定ファイルが見つかりません: {resolved_path}")
        return {}
    try:
        with open(resolved_path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
        if isinstance(data, dict) and 'base_config' in data:
            return data['base_config']
        if isinstance(data, dict):
            return data
        logger.warning(f"{resolved_path} の形式が認識できません。辞書形式を想定しています。")
    except Exception as exc:
        logger.error(f"追加の設定読み込みに失敗しました ({resolved_path}): {exc}")
    return {}


def ensure_dir(path: Path) -> None:
    """指定されたパスのディレクトリが存在しない場合、作成する"""
    path.mkdir(parents=True, exist_ok=True)

def find_exist_label_pairs(exist_label_dir: str) -> list:
    """
    exist_labelディレクトリからWAV/TXTペアを検出
    
    Returns:
        list: [(wav_path, txt_path or None), ...] のタプルリスト
              txt が None の場合は評価せず推論のみ実行する。
    """
    exist_dir = Path(exist_label_dir)
    if not exist_dir.exists():
        logger.warning(f"exist_labelディレクトリが見つかりません: {exist_dir}")
        return []
    
    pairs = []
    for wav_file in exist_dir.glob("*.wav"):
        txt_file = wav_file.with_suffix('.txt')
        if txt_file.exists():
            pairs.append((str(wav_file), str(txt_file)))
        else:
            logger.warning(
                f"対応するTXTファイルが見つかりません (推論のみ実行します): {wav_file}"
            )
            # ★ TXT が無くても (wav, None) で登録して推論対象に含める
            pairs.append((str(wav_file), None))
    
    logger.info(f"検出されたWAVファイル: {len(pairs)}個 (TXTあり/なし含む)")
    return pairs

def parse_ground_truth_file(txt_path: str) -> list:
    """
    正解ラベルファイル（TXT）を解析してイベント区間リストを返す
    
    Args:
        txt_path: 正解ラベルファイルのパス
        
    Returns:
        list: [(start_time, end_time, label), ...] のタプルリスト
    """
    events = []
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 3:
                    start_time = float(parts[0])
                    end_time = float(parts[1])
                    label = parts[2]
                    events.append((start_time, end_time, label))
    except Exception as e:
        logger.error(f"正解ラベルファイルの解析に失敗: {txt_path}, エラー: {e}")
    
    return events

def evaluate_predictions(pred_intervals: dict, gt_events: list, classes: list) -> dict:
    """
    予測結果と正解を比較して評価メトリクスを計算
    正解データに含まれているイベントのみ評価対象とする

    Args:
        pred_intervals: 予測された区間辞書 {class_name: [(start, end), ...]}
        gt_events: 正解イベントリスト [(start, end, label), ...]
        classes: クラスリスト

    Returns:
        dict: 評価メトリクス
    """
    # ラベルの変換マッピング（exist_labelのラベルを実験クラスにマップ）
    label_mapping = {
        'f_sw': 'food_swallowing',
        's_sw': 'food_swallowing',
        'w_sw': 'water_swallowing',
        'ch': 'chewing',
        'sp': 'speech',
        'swallowing': 'swallowing',
        'chewing': 'chewing',
        'speech': 'speech',
        'others': 'others'
    }

    # 正解をクラス別に整理
    gt_intervals = {cls: [] for cls in classes}
    for start, end, label in gt_events:
        # ラベルを標準化
        mapped_label = label_mapping.get(label, label)
        if mapped_label in gt_intervals:
            gt_intervals[mapped_label].append((start, end))
        elif mapped_label not in classes and 'others' in gt_intervals:
            # 未知のラベルはothersにマップ
            gt_intervals['others'].append((start, end))

    # others / background を除外した候補クラス
    candidate_classes = [cls for cls in classes if cls not in ['others', 'background']]

    # ★ 正解データに一度でも登場したクラスだけを評価対象にする
    target_classes = [cls for cls in candidate_classes if len(gt_intervals.get(cls, [])) > 0]

    if not target_classes:
        # 評価対象クラスがなければ、このファイルの評価はスキップ
        logger.warning("正解データに評価対象クラスが含まれていないため、このファイルの評価をスキップします。")
        return {'overall': {}, 'by_class': {}, 'target_classes': []}

    # メトリクス計算（リスト形式で渡す）
    try:
        gt_list = [gt_intervals]
        pred_list = [pred_intervals]

        # 複数のIoU閾値での評価
        iou_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        metrics_dict = calculate_event_metrics(gt_list, pred_list, target_classes, iou_thresholds)

        # クラス別の詳細評価
        class_results = {}
        for class_name in target_classes:
            if gt_intervals[class_name] or pred_intervals.get(class_name, []):
                # 単一クラスでの評価
                single_gt = [{class_name: gt_intervals[class_name]}]
                single_pred = [{class_name: pred_intervals.get(class_name, [])}]
                single_metrics = calculate_event_metrics(single_gt, single_pred, [class_name], iou_thresholds)
                class_results[class_name] = single_metrics

        return {
            'overall': metrics_dict,
            'by_class': class_results,
            'target_classes': target_classes
        }
    except Exception as e:
        logger.error(f"評価メトリクス計算中にエラー: {e}")
        return {'overall': {}, 'by_class': {}, 'target_classes': []}


def run_inference_on_single_wav(
    wav_file_path_str: str,
    model: EventDetector,
    config: dict,
    output_dir: Path,
    experiment_name: str,
    gt_txt_path: str = None
) -> dict:
    """
    単一のWAVファイルに対してスライディングウィンドウ推論を実行し、結果を保存する。

    Args:
        wav_file_path_str: 入力WAVファイルのパス。
        model: 学習済みのEventDetectorモデル。
        config: 推論に使用する設定辞書。
        output_dir: 結果を保存するディレクトリ。
        experiment_name: 実験名 (出力ファイル名に使用)。
        gt_txt_path: 正解ラベルファイルのパス（評価用、オプション）。
        
    Returns:
        dict: 評価結果（正解ラベルがある場合）
    """
    wav_file_path = Path(wav_file_path_str)
    if not wav_file_path.is_file():
        logger.error(f"WAVファイルが見つかりません: {wav_file_path}")
        return {}

    logger.info(f"処理中: {wav_file_path.name} (モデル: {experiment_name})")

    # 設定から推論パラメータを取得
    target_sr = config["sr"]
    hop_length_samples = config["ssl_hop_length"]
    hop_time_sec = hop_length_samples / target_sr
    detection_threshold = config["threshold"]
    event_classes = config["classes"]
    label_short_map = config.get("label_short", LABEL_SHORT) # configにあれば優先

    # 音声ファイルの読み込みと前処理
    try:
        waveform, original_sr = torchaudio.load(str(wav_file_path))
    except Exception as e:
        logger.error(f"音声ファイル {wav_file_path} の読み込みに失敗: {e}")
        return {}

    if original_sr != target_sr:
        waveform = torchaudio.transforms.Resample(original_sr, target_sr)(waveform)
    if waveform.dim() > 1 and waveform.shape[0] > 1: # ステレオの場合モノラルに変換
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform.squeeze(0) # (samples,) の形状にする

    total_samples = waveform.shape[0]
    if total_samples == 0:
        logger.warning(f"音声ファイル {wav_file_path} は空です。スキップします。")
        return {}

    # スライディングウィンドウの設定
    chunk_duration_sec = config.get("inference_chunk_sec", 10.0)
    overlap_duration_sec = config.get("inference_overlap_sec", 3.0)
    step_duration_sec = chunk_duration_sec - overlap_duration_sec

    if step_duration_sec <= 0:
        logger.error(f"chunk_sec ({chunk_duration_sec}) は overlap_sec ({overlap_duration_sec}) より大きくする必要があります。")
        logger.info("音声を単一チャンクとして処理します。")
        chunk_duration_sec = total_samples / target_sr
        overlap_duration_sec = 0
        step_duration_sec = chunk_duration_sec
    
    chunk_samples = int(chunk_duration_sec * target_sr)
    step_samples = int(step_duration_sec * target_sr)

    if total_samples <= chunk_samples: # 音声が1チャンクより短いか等しい場合
        num_chunks = 1
        chunk_samples = total_samples # 全体を1チャンクとして扱う
    else:
        num_chunks = math.ceil(max(0, total_samples - chunk_samples) / step_samples) + 1
    
    # グローバルな確率バッファ (クラス数 x 総フレーム数)
    total_frames = math.ceil(total_samples / hop_length_samples)
    if total_frames == 0 and total_samples > 0: # 非常に短いファイルの場合
        total_frames = 1
    elif total_frames == 0 and total_samples == 0: # 音声データがない場合
         logger.warning(f"フレーム数が0です: {wav_file_path}。このファイルの出力生成をスキップします。")
         return {}
        
    global_probabilities = np.zeros((len(event_classes), total_frames), dtype=np.float32)
    # (オプション) オーバーラップ加算時の平均化のためのカウントバッファ
    # frame_prediction_counts = np.zeros(total_frames, dtype=np.float32)

    logger.info(f"  総サンプル数: {total_samples}, 総フレーム数: {total_frames}")
    logger.info(f"  チャンク(サンプル): {chunk_samples}, ステップ(サンプル): {step_samples}, チャンク数: {num_chunks}")

    model.eval() # モデルを評価モードに設定
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = DEVICE

    for i in range(num_chunks):
        start_sample_idx = i * step_samples
        end_sample_idx = min(start_sample_idx + chunk_samples, total_samples)
        audio_segment = waveform[start_sample_idx:end_sample_idx]

        if audio_segment.numel() == 0:
            continue
        
        # (1, samples) の形状でモデルに入力
        input_tensor = audio_segment.unsqueeze(0).to(model_device)

        with torch.no_grad():
            try:
                # モデルは (batch, num_classes, num_frames_in_segment) のロジットを出力すると仮定
                segment_logits = model(input_tensor)
                # ソフトマックス関数を適用して確率に変換 (num_classes, num_frames_in_segment)
                # 訓練時のsoftmax + CrossEntropyLossと一致させる
                segment_probs = torch.softmax(segment_logits[0], dim=0).cpu().numpy()
            except Exception as e:
                logger.error(f"{wav_file_path.name} のセグメント {i} でモデル推論中にエラー: {e}")
                logger.error(f"セグメント形状: {input_tensor.shape}")
                continue
        
        num_segment_frames = segment_probs.shape[1]
        # このセグメントの開始フレームのグローバルインデックス
        global_start_frame_idx = start_sample_idx // hop_length_samples

        # セグメントの確率をグローバルバッファにマージ
        for class_idx in range(len(event_classes)):
            for frame_idx_in_segment in range(num_segment_frames):
                global_frame_idx = global_start_frame_idx + frame_idx_in_segment
                if global_frame_idx < total_frames:
                    # オーバーラップ部分は最大値を取る (または平均化)
                    global_probabilities[class_idx, global_frame_idx] = max(
                        global_probabilities[class_idx, global_frame_idx],
                        segment_probs[class_idx, frame_idx_in_segment]
                    )
                    # 平均化する場合:
                    # global_probabilities[class_idx, global_frame_idx] += segment_probs[class_idx, frame_idx_in_segment]
                    # if class_idx == 0: frame_prediction_counts[global_frame_idx] += 1
    
    # 平均化する場合の後処理:
    # frame_prediction_counts[frame_prediction_counts == 0] = 1 # ゼロ除算を回避
    # global_probabilities = global_probabilities / frame_prediction_counts[None, :]

    # マージされたグローバル確率を時間区間に変換
    merged_probs_tensor = torch.from_numpy(global_probabilities)
    
    # model_output_to_intervals が local_rank を必要とするか確認。
    # シングルプロセスなので0を渡すか、不要なら引数から削除。
    # 元のスクリプトでは local_rank を渡していたので、ここでは0を渡す想定。
    # 不要な場合は metrics.py の model_output_to_intervals の定義から削除してください。
    try:
        detected_intervals = model_output_to_intervals(
            merged_probs_tensor, detection_threshold, hop_time_sec, event_classes #, local_rank=0 # 必要なら追加
        )
    except TypeError as te: # local_rank 引数が不要な場合のエラーハンドリング
        if "local_rank" in str(te):
            logger.warning("model_output_to_intervals が local_rank 引数を受け付けません。local_rankなしで再試行します。")
            detected_intervals = model_output_to_intervals(
                merged_probs_tensor, detection_threshold, hop_time_sec, event_classes
            )
        else:
            raise te


    # 結果をファイルに書き出し
    output_filename = f"{experiment_name}_{wav_file_path.stem}.txt"
    output_file_full_path = output_dir / output_filename

    # othersクラスを除外して出力（嚥下と咀嚼のみ）
    target_output_classes = [cls for cls in event_classes if cls not in ['others', 'background']]
    
    output_lines = []
    for class_name in target_output_classes:
        short_label = label_short_map.get(class_name, class_name)
        if class_name in detected_intervals:
            for start_time, end_time in detected_intervals[class_name]:
                output_lines.append(f"{start_time:.6f}\t{end_time:.6f}\t{short_label}")
    
    output_lines.sort(key=lambda line: float(line.split("\t")[0])) # 開始時間でソート

    try:
        with open(output_file_full_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(output_lines))
        logger.info(f"  検出結果を保存しました: {output_file_full_path}")
    except IOError as e:
        logger.error(f"出力ファイル {output_file_full_path} の書き込みに失敗: {e}")
    
    # 評価実行（正解ラベルがある場合）
    evaluation_results = {}
    if gt_txt_path and Path(gt_txt_path).exists():
        logger.info(f"  評価を実行中... (正解ラベル: {gt_txt_path})")
        gt_events = parse_ground_truth_file(gt_txt_path)
        if gt_events:
            evaluation_results = evaluate_predictions(detected_intervals, gt_events, event_classes)
            
            # 評価結果をログ出力
            if evaluation_results and evaluation_results.get('overall'):
                overall_metrics = evaluation_results['overall']
                by_class_metrics = evaluation_results['by_class']
                target_classes = evaluation_results['target_classes']
                
                logger.info(f"    === 評価結果 (全区間) ===")
                
                # 全体の評価結果（IoU別）
                logger.info(f"    全体評価 (対象クラス: {', '.join(target_classes)}):")
                for iou_thr in sorted(overall_metrics.keys()):
                    precision, recall, f1 = overall_metrics[iou_thr]
                    logger.info(f"      IoU > {iou_thr:.1f}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
                
                # クラス別評価結果
                for class_name in target_classes:
                    if class_name in by_class_metrics:
                        logger.info(f"    {class_name}:")
                        class_metrics = by_class_metrics[class_name]
                        for iou_thr in sorted(class_metrics.keys()):
                            precision, recall, f1 = class_metrics[iou_thr]
                            logger.info(f"      IoU > {iou_thr:.1f}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
            else:
                logger.warning("    評価メトリクスの計算に失敗しました")
        else:
            logger.warning(f"    正解ラベルファイル {gt_txt_path} が空または無効です")
    
    return evaluation_results


def parse_arguments() -> argparse.Namespace:
    """コマンドライン引数の定義と解析"""
    parser = argparse.ArgumentParser(
        description="WAVファイルに対してスライディングウィンドウ推論を実行します。"
    )
    parser.add_argument(
        "--wav",
        dest="wav_files",
        nargs="+",
        metavar="PATH",
        help="推論対象のWAVファイルを指定します（複数指定可）。"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="使用する設定JSONを指定します。省略時はスクリプトと同じディレクトリのconfig_classification_comparison.jsonを使用します。"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="推論結果を書き出すディレクトリを指定します。"
    )
    parser.add_argument(
        "--include-exist-label",
        action="store_true",
        help="--wav指定時でもdataset/exist_label内のWAV/TXTペアを併せて推論します。"
    )
    return parser.parse_args()


def main(cli_args: argparse.Namespace = None):
    """
    設定に基づいて各実験モデルで指定されたWAVファイルの推論を実行するメイン関数。
    exist_labelディレクトリの評価も含む。
    """
    args = cli_args or parse_arguments()

    output_dir_override = getattr(args, "output_dir", None)
    output_dir_path = (
        Path(output_dir_override).expanduser().resolve()
        if output_dir_override
        else Path(INFERENCE_OUTPUT_DIR)
    )
    ensure_dir(output_dir_path)

    config_override = getattr(args, "config", None)
    if config_override:
        config_path = Path(config_override).expanduser()
        base_config = load_base_config_from_json(config_path)
        config_path_for_log = config_path
    else:
        base_config = BASE_CONFIG.copy()
        config_path_for_log = BASE_CONFIG_JSON_FILE

    if not base_config:
        logger.error("基本設定を読み込めませんでした。configファイルのパスを確認してください。")
        return

    logger.info(f"使用する基本設定: {config_path_for_log}")

    include_exist_label = (
        not getattr(args, "wav_files", None) or getattr(args, "include_exist_label", False)
    )
    wav_txt_pairs = find_exist_label_pairs(EXIST_LABEL_DIR) if include_exist_label else []

    manual_sources = []
    if getattr(args, "wav_files", None):
        manual_sources.extend(args.wav_files)
    elif AUDIO_FILES_TO_PROCESS:
        manual_sources.extend(AUDIO_FILES_TO_PROCESS)

    manual_wavs = []
    for wav_path_str in manual_sources:
        wav_path = Path(wav_path_str).expanduser()
        try:
            wav_path = wav_path.resolve()
        except RuntimeError:
            wav_path = wav_path.absolute()

        if not wav_path.is_file():
            alt_path = (SCRIPT_DIR / Path(wav_path_str)).expanduser()
            try:
                alt_path = alt_path.resolve()
            except RuntimeError:
                alt_path = alt_path.absolute()
            if alt_path.is_file():
                wav_path = alt_path
            else:
                logger.error(f"指定されたWAVファイルが見つかりません: {wav_path}")
                continue
        manual_wavs.append((str(wav_path), None))

    if getattr(args, "wav_files", None) and not manual_wavs:
        logger.error("有効なWAVファイルが指定されませんでした。処理を終了します。")
        return

    # WAV/TXTペアと手動指定WAVの統合
    all_wav_files = wav_txt_pairs + manual_wavs

    if not all_wav_files:
        logger.warning("推論対象のWAVファイルが見つかりません。--wavでファイルを指定するか、EXIST_LABEL_DIR/AUDIO_FILES_TO_PROCESSを確認してください。")
        return

    # 全実験の評価結果を蓄積
    all_evaluation_results = {}

    for exp_specific_config in EXPERIMENTS:
        experiment_name = exp_specific_config["name"]
        logger.info(f"\n--- 実験 '{experiment_name}' の推論を開始 ---")

        # ベース設定と実験固有設定をマージ (深いコピーで元設定を保護)
        current_run_config = base_config.copy()

        additional_config_path = exp_specific_config.get("config_path")
        if additional_config_path:
            extra_cfg = load_additional_config(additional_config_path)
            if extra_cfg:
                current_run_config.update(extra_cfg)

        config_overrides = {k: v for k, v in exp_specific_config.items() if k not in CONFIG_METADATA_KEYS}
        current_run_config.update(config_overrides)

        if exp_specific_config.get("device_override"):
            current_run_config["device"] = exp_specific_config["device_override"]
        else:
            current_run_config.setdefault("device", str(DEVICE))

        current_run_config.setdefault("threshold", base_config.get("threshold", 0.5))

        # この実験の評価結果を格納
        exp_eval_results = []

        base_dir = Path(exp_specific_config.get("base_dir", MODELS_BASE_DIR))
        checkpoint_candidates = exp_specific_config.get("checkpoint_candidates")
        if not checkpoint_candidates:
            explicit_ckpt = exp_specific_config.get("checkpoint_path") or exp_specific_config.get("checkpoint_filename")
            if explicit_ckpt:
                checkpoint_candidates = [explicit_ckpt]
            else:
                checkpoint_candidates = DEFAULT_CHECKPOINT_CANDIDATES

        candidate_paths = []
        for candidate in checkpoint_candidates:
            candidate_path = Path(candidate)
            if not candidate_path.is_absolute():
                candidate_path = base_dir / experiment_name / candidate
            candidate_paths.append(candidate_path)

        checkpoint_load_path = None
        missing_candidates = []
        for candidate_path in candidate_paths:
            if candidate_path.is_file():
                checkpoint_load_path = candidate_path
                break
            missing_candidates.append(str(candidate_path))

        if checkpoint_load_path is None:
            logger.error(f"  チェックポイントが見つかりません。試行したパス: {missing_candidates}")
            continue

        device_override = exp_specific_config.get("device_override")
        model_device = torch.device(device_override) if device_override else DEVICE

        try:
            model = EventDetector(
                config=current_run_config,
                ssl_model_name=current_run_config.get("ssl_model_name"),
                freeze_feature_extractor=current_run_config.get("freeze_feature_extractor", current_run_config.get("default_freeze_fe")),
                freeze_transformer_layers=current_run_config.get("freeze_transformer_layers", current_run_config.get("default_freeze_transformer")),
                architecture=current_run_config.get("architecture"),
                feature_type=current_run_config.get("feature_type"),
                local_rank=0
            ).to(model_device)
        except Exception as e:
            logger.error(f"実験 '{experiment_name}' のモデル初期化に失敗: {e}")
            continue

        logger.info(f"  モデル重みをロード中: {checkpoint_load_path}")
        try:
            checkpoint = torch.load(checkpoint_load_path, map_location=model_device, weights_only=False)
            teacher_state_key = exp_specific_config.get("teacher_state_key", "teacher_state_dict")
            prefer_teacher_state = bool(exp_specific_config.get("prefer_teacher_state", False) or exp_specific_config.get("use_teacher_state", False) or checkpoint_load_path.name.endswith("teacher.pth"))

            state_dict_to_load = None
            if isinstance(checkpoint, dict):
                tensor_values_dict = all(isinstance(v, torch.Tensor) for v in checkpoint.values())
                if prefer_teacher_state and teacher_state_key in checkpoint:
                    state_dict_to_load = checkpoint[teacher_state_key]
                    logger.info(f"  チェックポイントから教師モデルのパラメータ('{teacher_state_key}')を読み込みます。")
                elif 'model_state_dict' in checkpoint:
                    state_dict_to_load = checkpoint['model_state_dict']
                elif teacher_state_key in checkpoint:
                    state_dict_to_load = checkpoint[teacher_state_key]
                    logger.info(f"  教師モデルのパラメータ('{teacher_state_key}')を読み込みます。")
                elif tensor_values_dict:
                    state_dict_to_load = checkpoint
                else:
                    for value in checkpoint.values():
                        if isinstance(value, dict) and value and all(isinstance(v, torch.Tensor) for v in value.values()):
                            state_dict_to_load = value
                            break
            else:
                state_dict_to_load = checkpoint

            if state_dict_to_load is None:
                raise RuntimeError("ロード可能なstate_dictがチェックポイント内に見つかりませんでした。")

            if hasattr(state_dict_to_load, 'keys') and any(key.startswith('module.') for key in state_dict_to_load.keys()):
                logger.info("  DDPの 'module.' プレフィックスを削除します。")
                state_dict_to_load = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict_to_load.items()}

            model.load_state_dict(state_dict_to_load)
            logger.info(f"  モデル重みを正常にロードしました: {experiment_name}")
        except Exception as e:
            logger.error(f"実験 '{experiment_name}' のモデル重みロードに失敗 ({checkpoint_load_path}): {e}")
            continue

        model.eval() # 評価モード

        # 検出された各WAVファイルに対して推論を実行
        for wav_path, txt_path in all_wav_files:
            eval_result = run_inference_on_single_wav(
                wav_file_path_str=wav_path,
                model=model,
                config=current_run_config,
                output_dir=output_dir_path,
                experiment_name=experiment_name,
                gt_txt_path=txt_path
            )
            
            if eval_result and eval_result.get('overall'):  # 評価結果がある場合
                wav_name = Path(wav_path).stem
                
                # 全IoU閾値での結果を保存
                overall_metrics = eval_result['overall']
                by_class_metrics = eval_result.get('by_class', {})
                
                file_result = {
                    'file': wav_name,
                    'overall_by_iou': {},
                    'classes_by_iou': {}
                }
                
                # 全IoU閾値での全体結果を保存
                for iou_thr, (precision, recall, f1) in overall_metrics.items():
                    file_result['overall_by_iou'][iou_thr] = {
                        'precision': precision,
                        'recall': recall,
                        'f1_score': f1
                    }
                
                # 全IoU閾値でのクラス別結果を保存
                for class_name in eval_result.get('target_classes', []):
                    if class_name in by_class_metrics:
                        class_metrics = by_class_metrics[class_name]
                        file_result['classes_by_iou'][class_name] = {}
                        for iou_thr, (cp, cr, cf1) in class_metrics.items():
                            file_result['classes_by_iou'][class_name][iou_thr] = {
                                'precision': cp,
                                'recall': cr,
                                'f1_score': cf1
                            }
                
                # 後方互換性のためIoU=0.1での結果も保存
                iou_01_metrics = overall_metrics.get(0.1, (0.0, 0.0, 0.0))
                precision, recall, f1 = iou_01_metrics
                file_result['overall'] = {
                    'precision': precision,
                    'recall': recall, 
                    'f1_score': f1
                }
                
                for class_name in eval_result.get('target_classes', []):
                    if class_name in by_class_metrics:
                        class_metrics = by_class_metrics[class_name]
                        iou_01_class = class_metrics.get(0.1, (0.0, 0.0, 0.0))
                        cp, cr, cf1 = iou_01_class
                        file_result[class_name] = {
                            'precision': cp,
                            'recall': cr,
                            'f1_score': cf1
                        }
                
                exp_eval_results.append(file_result)
        
                # 実験全体の評価結果をまとめ
        if exp_eval_results:
            all_evaluation_results[experiment_name] = exp_eval_results

            # ===== IoU=0.1 の全体平均（従来の出力を維持） =====
            overall_results_01 = [r['overall'] for r in exp_eval_results if 'overall' in r]
            if overall_results_01:
                avg_precision = np.mean([r['precision'] for r in overall_results_01])
                avg_recall = np.mean([r['recall'] for r in overall_results_01])
                avg_f1 = np.mean([r['f1_score'] for r in overall_results_01])

                logger.info(f"\n=== 実験 '{experiment_name}' 全体の評価結果 (IoU=0.1) ===")
                logger.info(f"ファイル数: {len(exp_eval_results)}")
                logger.info(f"全体平均 - Precision: {avg_precision:.3f}, Recall: {avg_recall:.3f}, F1: {avg_f1:.3f}")

            # ===== IoU別の全体平均F1 =====
            first_overall_by_iou = next(
                (r['overall_by_iou'] for r in exp_eval_results if 'overall_by_iou' in r),
                None
            )
            if first_overall_by_iou:
                iou_thresholds = sorted(first_overall_by_iou.keys())
                logger.info(f"=== 実験 '{experiment_name}' IoU別 全体平均F1-score ===")
                for iou_thr in iou_thresholds:
                    iou_metrics_list = [
                        r['overall_by_iou'][iou_thr]
                        for r in exp_eval_results
                        if 'overall_by_iou' in r and iou_thr in r['overall_by_iou']
                    ]
                    if not iou_metrics_list:
                        continue
                    avg_f1_iou = np.mean([m.get('f1_score', 0.0) for m in iou_metrics_list])
                    logger.info(f"IoU > {float(iou_thr):.1f}: F1 = {avg_f1_iou:.3f}")

            # ===== クラス別平均 (IoU=0.1) と IoU別F1 =====
            # classes_by_iou に現れたクラスを全部集める（water / food 両方拾う）
            target_classes = set()
            for r in exp_eval_results:
                classes_by_iou = r.get('classes_by_iou', {})
                for cls_name in classes_by_iou.keys():
                    target_classes.add(cls_name)
            target_classes = sorted(target_classes)

            for class_name in target_classes:
                # --- IoU=0.1 のクラス別平均 (従来互換用) ---
                class_results_01 = [
                    r[class_name]
                    for r in exp_eval_results
                    if class_name in r and isinstance(r[class_name], dict)
                ]
                if class_results_01:
                    class_avg_p = np.mean([r.get('precision', 0.0) for r in class_results_01])
                    class_avg_r = np.mean([r.get('recall', 0.0) for r in class_results_01])
                    class_avg_f1 = np.mean([r.get('f1_score', 0.0) for r in class_results_01])
                    logger.info(
                        f"{class_name}平均 (IoU=0.1) - Precision: {class_avg_p:.3f}, "
                        f"Recall: {class_avg_r:.3f}, F1: {class_avg_f1:.3f}"
                    )

                # --- IoU別のクラス平均F1 ---
                if first_overall_by_iou:
                    logger.info(f"  {class_name} - IoU別 平均F1-score")
                    for iou_thr in iou_thresholds:
                        per_class_iou_metrics = []
                        for r in exp_eval_results:
                            classes_by_iou = r.get('classes_by_iou', {})
                            if (
                                class_name in classes_by_iou
                                and iou_thr in classes_by_iou[class_name]
                            ):
                                per_class_iou_metrics.append(
                                    classes_by_iou[class_name][iou_thr].get('f1_score', 0.0)
                                )
                        if per_class_iou_metrics:
                            avg_f1_iou = np.mean(per_class_iou_metrics)
                            logger.info(
                                f"    IoU > {float(iou_thr):.1f}: F1 = {avg_f1_iou:.3f}"
                            )

    
    # 全体の評価サマリーを出力
    if all_evaluation_results:
        logger.info(f"\n{'='*50}")
        logger.info("全実験の評価サマリー")
        logger.info(f"{'='*50}")
        
        for exp_name, results in all_evaluation_results.items():
            overall_results = [r['overall'] for r in results if 'overall' in r]
            if overall_results:
                avg_f1 = np.mean([r['f1_score'] for r in overall_results])
                logger.info(f"{exp_name}: 平均F1-Score = {avg_f1:.3f} ({len(results)}ファイル)")
        
        # 2class_swallowing_vs_othersモデルのswallowingクラスの詳細分析
        if "2class_swallowing_vs_others" in all_evaluation_results:
            swallow_exp_results = all_evaluation_results["2class_swallowing_vs_others"]
            
            # swallowingクラスの結果がある被験者のリストを取得
            subjects_with_swallowing = [r for r in swallow_exp_results if 'classes_by_iou' in r and 'swallowing' in r['classes_by_iou']]
            
            if subjects_with_swallowing:
                logger.info(f"\n=== 2class_swallowing_vs_others - swallowingクラス IoU別平均結果 (被験者{len(subjects_with_swallowing)}人) ===")
                
                # 各IoU閾値での平均を計算
                iou_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                for iou_thr in iou_thresholds:
                    precision_values = []
                    recall_values = []
                    f1_values = []
                    
                    # 各被験者のこのIoU閾値での結果を収集
                    for file_result in subjects_with_swallowing:
                        swallowing_data = file_result['classes_by_iou']['swallowing']
                        if iou_thr in swallowing_data:
                            metrics = swallowing_data[iou_thr]
                            precision_values.append(metrics.get('precision', 0.0))
                            recall_values.append(metrics.get('recall', 0.0))
                            f1_values.append(metrics.get('f1_score', 0.0))
                    
                    if precision_values:  # このIoU閾値でデータがある場合
                        avg_precision = np.mean(precision_values)
                        avg_recall = np.mean(recall_values)
                        avg_f1 = np.mean(f1_values)
                        
                        logger.info(f"IoU > {iou_thr:.1f}: Precision={avg_precision:.3f}, Recall={avg_recall:.3f}, F1={avg_f1:.3f}")
                        
                        # 個別被験者の結果も表示
                        for i, (file_result, p, r, f) in enumerate(zip(subjects_with_swallowing, precision_values, recall_values, f1_values)):
                            subject_name = file_result['file']
                            logger.info(f"  被験者{i+1} ({subject_name}): P={p:.3f}, R={r:.3f}, F1={f:.3f}")
        
        # 結果をJSONファイルに保存
        results_file = output_dir_path / "evaluation_summary.json"
        try:
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(all_evaluation_results, f, indent=2, ensure_ascii=False)
            logger.info(f"\n評価結果を保存しました: {results_file}")
        except Exception as e:
            logger.error(f"評価結果の保存に失敗: {e}")


if __name__ == "__main__":
    main()
