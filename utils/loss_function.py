import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Clean STFT-based losses (vectorized, stable).
- mag_pha_stft: return mag/pha/com/real/imag for a 1D signal
- MAG_MSE_Loss: MSE on |STFT|
- COM_MSE_Loss: MSE on complex STFT (real+imag一起)
- RI_MSE_Loss : MSE on real + MSE on imag（與 COM 接近）
"""
def SI_SDR_LOSS(preds, target, eps=1e-8):
    # Step 1: zero-mean normalization
    preds = preds - preds.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    # Step 2: projection
    scale = (preds * target).sum(dim=-1, keepdim=True) / (target ** 2).sum(dim=-1, keepdim=True)
    projection = scale * target

    # Step 3: compute noise (difference)
    noise = preds - projection

    # Step 4: compute ratio
    ratio = (projection ** 2).sum(dim=-1) / (noise ** 2).sum(dim=-1).clamp(min=eps)

    # Step 5: return SI-SDR loss
    return -10 * torch.log10(ratio + eps).mean()
    
def _hann(win_size, device, dtype):
    return torch.hann_window(win_size, periodic=True, device=device, dtype=dtype)

def _stft_batch(x, n_fft, hop_size, win_size, center=True):
    """
    x: [B, C, L] -> complex STFT [B, C, F, T]
    """
    assert x.dim() == 3, f"Expected x shape [B, C, L], got {x.shape}"
    B, C, L = x.shape
    window = _hann(win_size, x.device, x.dtype)
    S = torch.stft(
        x.reshape(B * C, L),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    Freq, T = S.shape[-2], S.shape[-1]
    return S.view(B, C, Freq, T)

def _stft_1d(y, n_fft, hop_size, win_size, center=True):
    """
    y: [L] -> complex STFT [F, T]
    """
    assert y.dim() == 1, f"Expected 1D signal, got {y.shape}"
    window = _hann(win_size, y.device, y.dtype)
    S = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return S  # [F, T] complex

# -------------------------
# Public API
# -------------------------
def mag_pha_stft(y, n_fft=64, hop_size=16, win_size=64, compress_factor=1.0, center=True):
    hann_window = torch.hann_window(win_size).cuda()
    stft_spec = torch.stft(y, n_fft=n_fft, hop_length=hop_size, win_length=win_size, window=hann_window,
                           center=center, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
    # Get real and imaginary parts
    real_part = stft_spec.real
    imag_part = stft_spec.imag

    # compute magnitude and phase
    #mag = torch.sqrt(real_part.pow(2)+imag_part.pow(2)+1e-10)
    #pha = torch.atan2(real_part+1e-10, imag_part+1e-10)

    # Magnitude Compression
    #mag = torch.pow(mag, compress_factor)
    #com = torch.stack((mag*torch.cos(pha), mag*torch.sin(pha)), dim=-1)

    #return mag, pha, com, real_part, imag_part
    return real_part, imag_part

def MSE_LOSS(pred, gt):
    """
    Simple MSE in time domain.
    pred, gt: [B, C, L]
    """
    return F.mse_loss(pred, gt)

def MAE_LOSS(pred, gt):
    """
    input:
        pred: output from network
        mask: ground truth
    output:
        loss value (MAE)
    """
    mae = F.l1_loss(pred, gt)
    
    return mae

def MAG_MSE_Loss(pred, gt, n_fft=64, compress_factor=1.0):
    """
    input:
        pred: output from network
        mask: ground truth
    output:
        loss value (STFT_MSE)
    """
    assert pred.shape == gt.shape, f'The shapes of predicted and GT signals calculating STFT loss do not match!!!'
    
    total_loss = 0
    for b in range(pred.shape[0]):
        for c in range(pred.shape[1]):
            mag_pred, pha_pred, com_pred, _, _ = mag_pha_stft(pred[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            mag_gt, pha_gt, com_gt, _, _ = mag_pha_stft(gt[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            # real_pred, imag_pred = mag_pha_stft(pred[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            # real_gt, imag_gt = mag_pha_stft(gt[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)

            # Compute MSE loss
            mag_mse_loss = F.mse_loss(mag_pred, mag_gt)
            total_loss += mag_mse_loss

    return total_loss / (pred.shape[0]*pred.shape[1])

def COM_MSE_Loss(pred, gt, n_fft=64, compress_factor=1.0):
    """
    input:
        pred: output from network
        mask: ground truth
    output:
        loss value (STFT_MSE)
    """
    assert pred.shape == gt.shape, f'The shapes of predicted and GT signals calculating STFT loss do not match!!!'
    
    total_loss = 0
    for b in range(pred.shape[0]):
        for c in range(pred.shape[1]):
            mag_pred, pha_pred, com_pred, _, _ = mag_pha_stft(pred[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            mag_gt, pha_gt, com_gt, _, _ = mag_pha_stft(gt[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            # real_pred, imag_pred = mag_pha_stft(pred[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            # real_gt, imag_gt = mag_pha_stft(gt[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)

            # Compute MSE loss
            mag_mse_loss = F.mse_loss(com_pred, com_gt)
            total_loss += mag_mse_loss

    return total_loss / (pred.shape[0]*pred.shape[1])

def RI_MSE_Loss(pred, gt, n_fft=64, compress_factor=1.0):
    """
    input:
        pred: output from network
        mask: ground truth
    output:
        loss value (STFT_MSE)
    """
    assert pred.shape == gt.shape, f'The shapes of predicted and GT signals calculating STFT loss do not match!!!'
    
    total_loss = 0
    for b in range(pred.shape[0]):
        for c in range(pred.shape[1]):
            real_pred, imag_pred = mag_pha_stft(pred[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)
            real_gt, imag_gt = mag_pha_stft(gt[b, c, :].squeeze(), n_fft=n_fft, hop_size=n_fft//4, win_size=n_fft, compress_factor=compress_factor)

            # Compute MSE loss
            ri_mse_loss = F.mse_loss(real_pred, real_gt) + F.mse_loss(imag_pred, imag_gt)
            total_loss += ri_mse_loss

    return total_loss / (pred.shape[0]*pred.shape[1])

def MR_MAG_MSE_Loss(pred, gt, cfg=((64,16,64),(128,32,128),(256,64,256)), compress_factor=1.0, center=True):
    losses = []
    for n_fft, hop, win in cfg:
        losses.append(MAG_MSE_Loss(
            pred, gt,
            n_fft=n_fft, hop_size=hop, win_size=win,
            compress_factor=compress_factor, center=center
        ))
    return sum(losses) / len(losses)

def moving_average_conv(x, k=25):
    # depthwise 1D conv for smoothing
    B, C, L = x.shape
    kernel = torch.ones(C, 1, k, device=x.device, dtype=x.dtype) / k
    pad = k // 2
    return F.conv1d(x, kernel, padding=pad, groups=C)

def smoothed_envelope(x, k=25):
    return moving_average_conv(torch.abs(x), k=k)

def envelope_loss_smooth(pred, target, k=25, reduction='mean'):
    pred_env = smoothed_envelope(pred, k)
    tgt_env  = smoothed_envelope(target, k)
    return F.l1_loss(pred_env, tgt_env, reduction=reduction)

# --------------------------
# Anti-jitter pieces
# --------------------------
def tv_outside_qrs(pred, qrs_mask, eps=1.0):
    """Total variation only outside QRS to keep R-peak sharp."""
    if qrs_mask is None:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    qrs_mask = qrs_mask.to(pred.dtype)
    if qrs_mask.dim() == 2:  # [B,L] -> [B,1,L]
        qrs_mask = qrs_mask.unsqueeze(1)
 
    dx = pred[..., 1:] - pred[..., :-1]
    m  = (1 - qrs_mask[..., 1:]).clamp(0, 1)
    return (m * dx.abs()).sum() / m.sum().clamp_min(eps)

def hf_excess_loss(pred, target, fs=500, f_cut=80.0, slope=0.0,
                        n_fft=256, hop=64, win=256, center=True):
    """
    STFT-based high frequency excess loss:
    Penalizes only the high-frequency components where the predicted spectrum exceeds the ground truth.
    """
    P_stft = _stft_batch(pred, n_fft, hop, win, center=center)
    T_stft = _stft_batch(target, n_fft, hop, win, center=center)

    P_mag = P_stft.abs()
    T_mag = T_stft.abs()

    freqs = torch.fft.rfftfreq(n_fft, d=1.0/fs).to(pred.device)
    w = (freqs >= f_cut).float()
    if slope > 0:
        w = w * (1 + slope * (freqs - f_cut).clamp_min(0) / (freqs.max() - f_cut + 1e-9))
    w = w.view(1, 1, -1, 1).to(P_mag.dtype)  # [1,1,F,1] -> broadcast

    excess = (P_mag - T_mag).clamp_min(0.0)
    loss = (w * (excess ** 2)).mean()

    return loss

def qrs_loss(pred, target, qrs_mask=None):
    """
    Compute the QRS loss, which is the L1 loss only within the QRS regions.
    """
    loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

    if qrs_mask is not None and qrs_mask.sum() > 0:
        eps = 1e-6
        per_elem = F.l1_loss(pred, target, reduction='none')  # [B,C,L]
        mask = qrs_mask.to(per_elem.dtype)
        num = (per_elem * mask).sum(dim=(-1, -2))
        den = mask.sum(dim=(-1, -2)).clamp_min(eps)
        loss = (num / den).mean()

    return loss