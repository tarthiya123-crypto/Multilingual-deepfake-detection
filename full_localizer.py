"""FullIndicLocalizer: Frame-level 3-class speech deepfake detection & localization on XLS-R.

Classes derived strictly from 199-frame probabilities (4.0s @ 16 kHz, 20 ms stride):
  - Completely Real: fake_ratio < 0.03
  - Partially Fake:  0.03 <= fake_ratio < 0.95 (plus exact [start_sec, end_sec] spans)
  - Completely Fake: fake_ratio >= 0.95
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_curve
from transformers import Wav2Vec2Model

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
SR = 16000
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)  # 64000
FRAMES_PER_4S = 199
FRAME_SEC = 0.02

CLASS_NAMES = ("Completely Real", "Partially Fake", "Completely Fake")
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
LOWER_FAKE_RATIO = 0.03
UPPER_FAKE_RATIO = 0.95


class AcousticAugmenter:
    """Waveform-level additive noise (5-25 dB SNR, p=0.5) and random gain (0.6-1.4, p=0.3)."""

    def __init__(self, noise_prob: float = 0.5, gain_prob: float = 0.3, seed: int = 42):
        self.noise_prob = noise_prob
        self.gain_prob = gain_prob
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        out = wav.clone()
        if self.rng.random() < self.gain_prob:
            gain = self.rng.uniform(0.6, 1.4)
            out = out * gain
        if self.rng.random() < self.noise_prob:
            snr_db = self.rng.uniform(5.0, 25.0)
            sig_rms = float(torch.sqrt(torch.mean(out**2) + 1e-12))
            if sig_rms > 1e-6:
                raw_noise = torch.from_numpy(self.np_rng.standard_normal(out.shape, dtype=np.float32))
                # Mix white Gaussian and smoothed low-frequency ambient noise
                if self.rng.random() < 0.5 and out.shape[-1] >= 15:
                    k = torch.ones(1, 1, 9, dtype=torch.float32) / 9.0
                    n3 = raw_noise.view(1, 1, -1)
                    raw_noise = F.conv1d(n3, k, padding=4).view_as(out)
                noise_rms = float(torch.sqrt(torch.mean(raw_noise**2) + 1e-12))
                target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                out = out + raw_noise * (target_noise_rms / max(noise_rms, 1e-8))
        return torch.clamp(out, -1.0, 1.0)


class BoundaryAwareLocalizationLoss(nn.Module):
    """Frame BCEWithLogits + edge-aware transition sharpening + clip-level 3-class anchor."""

    def __init__(self, boundary_weight: float = 0.5):
        super().__init__()
        self.boundary_weight = boundary_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        if logits.shape[-1] < 2:
            return loss_bce
        probs = torch.sigmoid(logits)
        p_diff = torch.abs(probs[:, 1:] - probs[:, :-1])
        y_diff = torch.abs(targets[:, 1:] - targets[:, :-1])
        # Upweight actual splice boundaries so flat frames aren't over-smoothed into constants
        trans_mask = (y_diff > 0.5).float()
        edge_weights = 0.05 + 1.0 * trans_mask
        loss_boundary = torch.mean(edge_weights * torch.abs(p_diff - y_diff))

        # Soft complementary Dice across fake & genuine frames to sharpen partial vs full separation
        inter_f = (probs * targets).sum(dim=1)
        dice_f = (2.0 * inter_f + 1.0) / (probs.sum(dim=1) + targets.sum(dim=1) + 1.0)
        loss_dice = (1.0 - dice_f).mean()

        return loss_bce + self.boundary_weight * loss_boundary + 0.25 * loss_dice


class FullIndicLocalizer(nn.Module):
    """XLS-R (25-layer learnable softmax, top-4 transformer layers unfrozen) + 2-layer BiGRU + local residual + frame head."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        local_files_only: bool = True,
        unfreeze_top_k: int = 4,
        gru_hidden: int = 256,
        gru_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.model_name = model_name
        self.unfreeze_top_k = unfreeze_top_k
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.xlsr = Wav2Vec2Model.from_pretrained(model_name, local_files_only=local_files_only)

        num_layers = len(self.xlsr.encoder.layers)
        self.freeze_until = max(0, num_layers - unfreeze_top_k)

        for p in self.xlsr.parameters():
            p.requires_grad_(False)
        for layer in self.xlsr.encoder.layers[self.freeze_until:]:
            for p in layer.parameters():
                p.requires_grad_(True)

        hidden_size = self.xlsr.config.hidden_size
        self.layer_weights = nn.Parameter(torch.ones(num_layers + 1))
        self.bigru = nn.GRU(
            input_size=hidden_size,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        # Preserve sharp ~20ms local frame cues directly alongside BiGRU sequential context
        self.local_skip = nn.Linear(hidden_size, gru_hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen CNN + lower encoder layers deterministic during training
        self.xlsr.feature_extractor.eval()
        self.xlsr.feature_projection.eval()
        self.xlsr.encoder.pos_conv_embed.eval()
        self.xlsr.encoder.dropout.eval()
        for layer in self.xlsr.encoder.layers[: self.freeze_until]:
            layer.eval()
        return self

    @staticmethod
    def _standardize_waveforms(wav: torch.Tensor) -> torch.Tensor:
        """Zero-mean, unit-variance per-clip normalization matching Wav2Vec2FeatureExtractor."""
        mean = wav.mean(dim=-1, keepdim=True)
        var = wav.var(dim=-1, keepdim=True, unbiased=False)
        return (wav - mean) / torch.sqrt(var + 1e-7)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """Compute [Batch, T_frames] frame logits from [Batch, Samples] 16 kHz audio."""
        if input_values.dim() == 1:
            input_values = input_values.unsqueeze(0)
        norm_inputs = self._standardize_waveforms(input_values)

        with torch.no_grad():
            extract_features = self.xlsr.feature_extractor(norm_inputs).transpose(1, 2)
            hidden_states, _ = self.xlsr.feature_projection(extract_features)
            hidden_states = hidden_states + self.xlsr.encoder.pos_conv_embed(hidden_states)
            hidden_states = self.xlsr.encoder.dropout(hidden_states)
            frozen_states = [hidden_states]
            for layer in self.xlsr.encoder.layers[: self.freeze_until]:
                hidden_states = layer(hidden_states)
                frozen_states.append(hidden_states)

        cur = hidden_states.detach()
        if self.training and self.unfreeze_top_k > 0:
            cur = cur.requires_grad_(True)
        top_states = []
        for layer in self.xlsr.encoder.layers[self.freeze_until:]:
            cur = layer(cur)
            top_states.append(cur)

        all_hs = torch.stack(frozen_states + top_states, dim=0)  # [25, B, T, 1024]
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        fused = (all_hs * weights).sum(dim=0)  # [B, T, 1024]
        gru_out, _ = self.bigru(fused)
        combined = gru_out + self.local_skip(fused)
        logits = self.classifier(self.dropout(combined)).squeeze(-1)  # [B, T]
        return logits

    def optimizer_param_groups(self) -> list[dict[str, Any]]:
        top_params = [
            p for layer in self.xlsr.encoder.layers[self.freeze_until:] for p in layer.parameters() if p.requires_grad
        ]
        gru_head_params = (
            list(self.bigru.parameters())
            + list(self.local_skip.parameters())
            + list(self.classifier.parameters())
        )
        return [
            {"params": top_params, "lr": 1e-5, "weight_decay": 0.01, "name": "xlsr_top4"},
            {"params": [self.layer_weights], "lr": 1e-3, "weight_decay": 0.0, "name": "layer_weights"},
            {"params": gru_head_params, "lr": 1e-4, "weight_decay": 0.01, "name": "bigru_head"},
        ]

    def trainable_state_dict(self) -> dict[str, Any]:
        return {
            "top_layers": {
                str(i): self.xlsr.encoder.layers[i].state_dict()
                for i in range(self.freeze_until, len(self.xlsr.encoder.layers))
            },
            "layer_weights": self.layer_weights.detach().cpu(),
            "bigru": self.bigru.state_dict(),
            "local_skip": self.local_skip.state_dict(),
            "classifier": self.classifier.state_dict(),
        }

    def load_trainable_state_dict(self, state: dict[str, Any]) -> None:
        for idx_str, sd in state["top_layers"].items():
            self.xlsr.encoder.layers[int(idx_str)].load_state_dict(sd, strict=True)
        with torch.no_grad():
            self.layer_weights.copy_(state["layer_weights"])
        self.bigru.load_state_dict(state["bigru"], strict=True)
        if "local_skip" in state:
            self.local_skip.load_state_dict(state["local_skip"], strict=True)
        self.classifier.load_state_dict(state["classifier"], strict=True)

    def save_checkpoint(self, path: str | Path, **meta: Any) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "FullIndicLocalizer",
            "model_name": self.model_name,
            "unfreeze_top_k": self.unfreeze_top_k,
            "gru_hidden": self.gru_hidden,
            "gru_layers": self.gru_layers,
            "trainable_state": self.trainable_state_dict(),
            **meta,
        }
        tmp_path = out_path.with_suffix(".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> tuple["FullIndicLocalizer", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            model_name=ckpt.get("model_name", MODEL_NAME),
            local_files_only=local_files_only,
            unfreeze_top_k=int(ckpt.get("unfreeze_top_k", 4)),
            gru_hidden=int(ckpt.get("gru_hidden", 256)),
            gru_layers=int(ckpt.get("gru_layers", 2)),
        )
        model.load_trainable_state_dict(ckpt["trainable_state"])
        model.to(device)
        model.eval()
        return model, ckpt


def probs_to_class_and_segments(
    probs_1d: np.ndarray,
    threshold: float = 0.5,
    total_duration_sec: float = CLIP_SECONDS,
    merge_gap_sec: float = 0.06,
    min_seg_sec: float = 0.04,
    lower_ratio: float = LOWER_FAKE_RATIO,
    upper_ratio: float = UPPER_FAKE_RATIO,
) -> dict[str, Any]:
    """Convert [T_frames] fake probabilities to 3-class prediction & localized timestamps."""
    probs = np.asarray(probs_1d, dtype=np.float32)
    n_frames = max(len(probs), 1)
    mask = probs > threshold
    fake_ratio = float(mask.mean())

    if fake_ratio >= upper_ratio:
        verdict = "Completely Fake"
        class_idx = 2
    elif fake_ratio >= lower_ratio:
        verdict = "Partially Fake"
        class_idx = 1
    else:
        verdict = "Completely Real"
        class_idx = 0

    frame_dt = total_duration_sec / float(n_frames)
    segments: list[dict[str, float]] = []
    if verdict == "Completely Fake":
        segments.append({
            "start_sec": 0.0,
            "end_sec": round(total_duration_sec, 3),
            "confidence": round(float(probs.mean()), 4),
            "peak_confidence": round(float(probs.max()), 4),
        })
    elif verdict == "Partially Fake":
        raw_spans: list[tuple[int, int]] = []
        in_span = False
        s_idx = 0
        for i, flag in enumerate(mask):
            if flag and not in_span:
                in_span = True
                s_idx = i
            elif not flag and in_span:
                in_span = False
                raw_spans.append((s_idx, i))
        if in_span:
            raw_spans.append((s_idx, n_frames))

        merged: list[tuple[int, int]] = []
        max_gap_frames = int(round(merge_gap_sec / max(frame_dt, 1e-6)))
        for st, en in raw_spans:
            if merged and st - merged[-1][1] <= max_gap_frames:
                merged[-1] = (merged[-1][0], en)
            else:
                merged.append((st, en))

        for st, en in merged:
            dur = (en - st) * frame_dt
            if dur >= min_seg_sec or len(merged) == 1:
                segments.append({
                    "start_sec": round(st * frame_dt, 3),
                    "end_sec": round(en * frame_dt, 3),
                    "confidence": round(float(probs[st:en].mean()), 4),
                    "peak_confidence": round(float(probs[st:en].max()), 4),
                })

    return {
        "verdict": verdict,
        "class_idx": class_idx,
        "fake_ratio": round(fake_ratio, 4),
        "mean_prob": round(float(probs.mean()), 4),
        "max_prob": round(float(probs.max()), 4),
        "segments": segments,
    }


def compute_frame_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Equal Error Rate (%) at frame granularity."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float32).ravel()
    if len(np.unique(yt)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(yt, ys, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)


def compute_classification_metrics(
    y_true_cls: list[int] | np.ndarray,
    y_pred_cls: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Compute overall 3-class accuracy, per-class accuracies, and 3x3 confusion matrix."""
    yt = np.asarray(y_true_cls, dtype=np.int64)
    yp = np.asarray(y_pred_cls, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    overall_acc = float((yt == yp).mean() * 100.0) if len(yt) else 0.0
    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        denom = int(cm[idx].sum())
        per_class[name] = round(float(cm[idx, idx] / denom * 100.0), 2) if denom > 0 else 0.0
    return {
        "overall_acc": round(overall_acc, 2),
        "per_class_acc": per_class,
        "confusion_matrix": cm.tolist(),
        "total": int(len(yt)),
    }
