"""Moteur d'explicabilité verrouillé (Grad-CAM, Token Grad-CAM, Attention Rollout)."""

from __future__ import annotations

import base64
import io
import logging
import math
import threading
from typing import Any, Callable

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from backend.config import IMAGE_SIZE

logger = logging.getLogger(__name__)

# Verrou global unique protégeant toutes les passes PyTorch, hooks et états fused_attn.
EXPLAIN_LOCK = threading.Lock()


def _safe_minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Normalise proprement un tableau 2D float32 vers [0, 1] sans NaN/division par 0."""
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    vmin = float(clean.min())
    vmax = float(clean.max())
    denom = vmax - vmin
    if denom <= 1e-8:
        return np.zeros_like(clean, dtype=np.float32)
    return np.clip((clean - vmin) / denom, 0.0, 1.0)


def _upsample_2d_tensor(cam_2d: torch.Tensor, size: int = IMAGE_SIZE, mode: str = "bicubic") -> np.ndarray:
    """Suréchantillonne un tenseur (1, 1, H, W) vers (size, size) float32 normalisé."""
    if mode == "bicubic":
        up = F.interpolate(cam_2d, size=(size, size), mode="bicubic", align_corners=False)
    else:
        up = F.interpolate(cam_2d, size=(size, size), mode="bilinear", align_corners=False)
    arr = up[0, 0].detach().float().cpu().numpy()
    return _safe_minmax_norm(arr)


def compute_resnet_gradcam_unlocked(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    device: str,
) -> np.ndarray:
    """Grad-CAM ResNet50 sur model.layer4[-1] (à appeler sous EXPLAIN_LOCK)."""
    target_layer = getattr(model, "layer4")[-1]
    act_box: dict[str, torch.Tensor] = {}
    grad_box: dict[str, torch.Tensor] = {}
    tensor_hook_handle: Any = None

    def fwd_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal tensor_hook_handle
        act_box["tensor"] = output
        if output.requires_grad:
            tensor_hook_handle = output.register_hook(
                lambda grad: grad_box.__setitem__("tensor", grad.detach())
            )

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = input_tensor.to(device).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            score = logits.float()[0, int(target_class)]
            score.backward()

        act = act_box.get("tensor")
        grad = grad_box.get("tensor")
        if act is None or grad is None:
            raise RuntimeError("Hooks ResNet50 Grad-CAM incomplets (activations ou gradients absents).")

        act_f = act.detach().float()
        grad_f = grad.detach().float()
        weights = grad_f.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act_f).sum(dim=1, keepdim=True))
        return _upsample_2d_tensor(cam, size=IMAGE_SIZE, mode="bilinear")
    finally:
        if tensor_hook_handle is not None:
            tensor_hook_handle.remove()
        handle.remove()
        model.zero_grad(set_to_none=True)


def compute_vit_token_gradcam_unlocked(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    device: str,
) -> np.ndarray:
    """Token Grad-CAM ViT-Base sur model.blocks[-1].norm1 (à appeler sous EXPLAIN_LOCK)."""
    target_layer = getattr(model, "blocks")[-1].norm1
    act_box: dict[str, torch.Tensor] = {}
    grad_box: dict[str, torch.Tensor] = {}
    tensor_hook_handle: Any = None

    def fwd_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal tensor_hook_handle
        act_box["tensor"] = output
        if output.requires_grad:
            tensor_hook_handle = output.register_hook(
                lambda grad: grad_box.__setitem__("tensor", grad.detach())
            )

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = input_tensor.to(device).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            score = logits.float()[0, int(target_class)]
            score.backward()

        act = act_box.get("tensor")
        grad = grad_box.get("tensor")
        if act is None or grad is None:
            raise RuntimeError("Hooks ViT Token Grad-CAM incomplets.")

        # Suppression du token CLS (index 0) pour conserver les 196 patchs (14x14).
        patch_act = act.detach().float()[:, 1:, :]
        patch_grad = grad.detach().float()[:, 1:, :]
        n_tokens = patch_act.shape[1]
        grid = int(round(math.sqrt(n_tokens)))
        if grid * grid != n_tokens:
            raise RuntimeError(f"Nombre de patchs ViT inattendu pour reshape 2D : {n_tokens}")

        token_scores = F.relu((patch_grad * patch_act).sum(dim=-1))
        cam_grid = token_scores.reshape(1, 1, grid, grid)
        return _upsample_2d_tensor(cam_grid, size=IMAGE_SIZE, mode="bicubic")
    finally:
        if tensor_hook_handle is not None:
            tensor_hook_handle.remove()
        handle.remove()
        model.zero_grad(set_to_none=True)


def _make_explicit_attn_wrapper(attn_mod: nn.Module, store: list[torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Repli sûr si attn_drop est contourné : calcule explicitement l'attention post-softmax."""

    def explicit_forward(x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        qkv = attn_mod.qkv(x).reshape(batch, seq_len, 3, attn_mod.num_heads, attn_mod.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q_norm = getattr(attn_mod, "q_norm", None)
        k_norm = getattr(attn_mod, "k_norm", None)
        if callable(q_norm):
            q = q_norm(q)
        if callable(k_norm):
            k = k_norm(k)
        q = q * attn_mod.scale
        attn_scores = q @ k.transpose(-2, -1)
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask
        attn_probs = attn_scores.float().softmax(dim=-1)
        store.append(attn_probs.detach().cpu())
        attn_probs = attn_probs.to(v.dtype)
        attn_probs = attn_mod.attn_drop(attn_probs)
        out = (attn_probs @ v).transpose(1, 2).reshape(batch, seq_len, channels)
        out = attn_mod.proj(out)
        out = attn_mod.proj_drop(out)
        return out

    return explicit_forward


def _aggregate_rollout(attn_maps: list[torch.Tensor]) -> np.ndarray:
    """Agrège les matrices d'attention (Abnar & Zuidema) depuis le bloc 0 jusqu'au dernier."""
    if not attn_maps:
        raise RuntimeError("Aucune carte d'attention capturée pour l'Attention Rollout.")
    n_tokens = attn_maps[0].shape[-1]
    eye = torch.eye(n_tokens, dtype=torch.float32)
    rollout = eye.clone()

    for attn in attn_maps:
        # attn : (1, heads, N, N) -> moyenne inter-têtes
        a_mean = attn[0].float().mean(dim=0)
        a_res = 0.5 * a_mean + 0.5 * eye
        a_res = a_res / a_res.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rollout = a_res @ rollout

    cls_to_patches = rollout[0, 1:]
    n_patches = cls_to_patches.shape[0]
    grid = int(round(math.sqrt(n_patches)))
    if grid * grid != n_patches:
        raise RuntimeError(f"Nombre de patchs invalide pour Attention Rollout : {n_patches}")

    grid_tensor = cls_to_patches.reshape(1, 1, grid, grid)
    norm_grid = _safe_minmax_norm(grid_tensor[0, 0].numpy())
    t_norm = torch.from_numpy(norm_grid).unsqueeze(0).unsqueeze(0)
    return _upsample_2d_tensor(t_norm, size=IMAGE_SIZE, mode="bicubic")


def compute_vit_attention_rollout_unlocked(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: str,
) -> np.ndarray:
    """Attention Rollout ViT-Base indépendant de la classe (à appeler sous EXPLAIN_LOCK)."""
    blocks = getattr(model, "blocks")
    saved_fused: list[tuple[nn.Module, bool]] = []
    handles: list[Any] = []
    saved_forwards: list[tuple[nn.Module, Callable[..., torch.Tensor]]] = []
    attn_maps: list[torch.Tensor] = []

    def capture_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        if isinstance(output, torch.Tensor) and output.ndim == 4:
            attn_maps.append(output.detach().float().cpu())

    try:
        model.eval()
        for blk in blocks:
            attn_mod = blk.attn
            if hasattr(attn_mod, "fused_attn"):
                saved_fused.append((attn_mod, bool(attn_mod.fused_attn)))
                attn_mod.fused_attn = False
            if hasattr(attn_mod, "attn_drop"):
                handles.append(attn_mod.attn_drop.register_forward_hook(capture_hook))

        x = input_tensor.to(device).detach()
        with torch.no_grad():
            model(x)

        # Repli de sécurité si attn_drop est absent ou n'a pas été exécuté par cette build timm.
        if len(attn_maps) != len(blocks):
            attn_maps.clear()
            for handle in handles:
                handle.remove()
            handles.clear()
            for blk in blocks:
                attn_mod = blk.attn
                saved_forwards.append((attn_mod, attn_mod.forward))
                attn_mod.forward = _make_explicit_attn_wrapper(attn_mod, attn_maps)
            with torch.no_grad():
                model(x)

        if len(attn_maps) != len(blocks):
            raise RuntimeError(
                f"Capture Attention Rollout incomplète : {len(attn_maps)}/{len(blocks)} blocs."
            )
        return _aggregate_rollout(attn_maps)
    finally:
        for handle in handles:
            handle.remove()
        for attn_mod, original_fwd in saved_forwards:
            attn_mod.forward = original_fwd
        for attn_mod, was_fused in saved_fused:
            attn_mod.fused_attn = was_fused


def compute_resnet_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    device: str,
) -> np.ndarray:
    with EXPLAIN_LOCK:
        return compute_resnet_gradcam_unlocked(model, input_tensor, target_class, device)


def compute_vit_token_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    device: str,
) -> np.ndarray:
    with EXPLAIN_LOCK:
        return compute_vit_token_gradcam_unlocked(model, input_tensor, target_class, device)


def compute_vit_attention_rollout(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: str,
) -> np.ndarray:
    with EXPLAIN_LOCK:
        return compute_vit_attention_rollout_unlocked(model, input_tensor, device)


def encode_rgb_png_b64(img_rgb: np.ndarray) -> str:
    """Encode une image RGB uint8 (H, W, 3) en PNG base64 sans préfixe data-URI."""
    pil_img = Image.fromarray(np.clip(img_rgb, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_heatmap_rgba_b64(heatmap: np.ndarray, cmap_name: str = "inferno") -> str:
    """Convertit une carte [0,1] en PNG RGBA transparent à l'aide de matplotlib.colormaps."""
    h = _safe_minmax_norm(heatmap)
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgba_float = cmap(h)
    rgb_u8 = np.clip(rgba_float[..., :3] * 255.0, 0, 255).astype(np.uint8)

    # Fond quasi-transparent sous 0.08 afin que la coupe IRM reste parfaitement lisible.
    alpha_curve = np.where(
        h < 0.08,
        0.0,
        np.power(np.clip((h - 0.08) / 0.92, 0.0, 1.0), 0.85) * 230.0,
    )
    rgba = np.dstack([rgb_u8, np.clip(alpha_curve, 0, 255).astype(np.uint8)])
    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_mask_rgba_b64(
    mask_binary: np.ndarray,
    is_fallback: bool = False,
) -> str:
    """Encode un masque binaire (224x224) en PNG RGBA avec contour net (teal ou ambre)."""
    mask_u8 = (mask_binary > 0).astype(np.uint8)
    h, w = mask_u8.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    border = (mask_u8 > 0) & (eroded == 0)

    if is_fallback:
        fill_rgb = (217, 119, 6)   # Ambre discret pour signaler un repli Grad-CAM
        edge_rgb = (251, 191, 36)
    else:
        fill_rgb = (13, 148, 136)  # Teal médical pour U-Net
        edge_rgb = (45, 212, 191)

    fill_mask = mask_u8 > 0
    rgba[fill_mask, 0] = fill_rgb[0]
    rgba[fill_mask, 1] = fill_rgb[1]
    rgba[fill_mask, 2] = fill_rgb[2]
    rgba[fill_mask, 3] = 105

    rgba[border, 0] = edge_rgb[0]
    rgba[border, 1] = edge_rgb[1]
    rgba[border, 2] = edge_rgb[2]
    rgba[border, 3] = 240

    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
