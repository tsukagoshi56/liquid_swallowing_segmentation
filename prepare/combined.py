import os, torch, torchaudio
from tqdm import tqdm

folder = "/home/tsukagoshitoshihiro/workspace/FIT2025/ssl-swallow-segmentation/dataset/sniff"
target_sr = 16000
files = sorted([f for f in os.listdir(folder) if f.endswith(".WAV")])

combined = None
for f in tqdm(files):
    path = os.path.join(folder, f)
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    wav = wav.mean(dim=0, keepdim=True)  # モノラル化
    combined = wav if combined is None else combined + wav

combined /= len(files)
torchaudio.save("combined_output.wav", combined, sample_rate=target_sr)
