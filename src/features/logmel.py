"""Mel spectrograms in decibels, scaled to [-1, 1]. Quiet details stay visible to the GAN."""
import librosa
import numpy as np
import torch

SR, N_FFT, HOP, N_MELS, FRAMES = 16000, 2048, 512, 256, 128
DB_MIN, DB_MAX = -50.0, 40.0


def wave_to_logmel(waves: torch.Tensor) -> torch.Tensor:
    """(batch, samples) in [-1, 1] -> (batch, N_MELS, FRAMES) in [-1, 1]."""
    window = torch.hann_window(N_FFT, device=waves.device)
    spec = torch.stft(waves, N_FFT, HOP, window=window, pad_mode='constant', return_complex=True)
    bank = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)).to(waves)
    db = 10 * torch.log10(torch.matmul(bank, spec.abs() ** 2).clamp(min=1e-10))
    scaled = ((db - DB_MIN) / (DB_MAX - DB_MIN) * 2 - 1).clamp(-1, 1)[..., :FRAMES]
    return torch.nn.functional.pad(scaled, (0, FRAMES - scaled.shape[-1]), value=-1.0)


def logmel_to_mel(logmel: np.ndarray) -> np.ndarray:
    """Back to the power mel spectrogram that librosa and the Streamlit app use."""
    scaled = (np.clip(logmel, -1, 1) + 1) / 2
    return np.where(scaled > 0, 10 ** ((scaled * (DB_MAX - DB_MIN) + DB_MIN) / 10), 0.0)


def logmel_to_wave(logmel: np.ndarray, n_iter: int = 64) -> np.ndarray:
    return librosa.feature.inverse.mel_to_audio(
        logmel_to_mel(logmel)[:, :126], sr=SR, n_fft=N_FFT, hop_length=HOP, n_iter=n_iter)
