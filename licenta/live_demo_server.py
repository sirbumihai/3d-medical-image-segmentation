"""
live_demo_server.py  --  MAMA-MIA Live Demo v5
Schimbari fata de v4:
  - tema alba (fundal alb)
  - HTML separat in templates/index.html
  - progress SSE (Server-Sent Events) cu log live in browser
  - fara emoticoane, fara footer, fara badge LIVE DEMO
  - avertisment Flask eliminat (waitress)
"""

import os, sys, tempfile, time, traceback, shutil, json, uuid, threading, queue, logging
import numpy as np

# Silențiază avertismentele de dezvoltare și bannerele de startup ale Flask/Werkzeug
class FlaskStartupFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not ("development server" in msg or "Running on" in msg or "Press CTRL+C to quit" in msg)
logging.getLogger("werkzeug").addFilter(FlaskStartupFilter())


from flask import Flask, request, jsonify, render_template, Response
import SimpleITK as sitk
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from scipy.ndimage import zoom, binary_closing, binary_fill_holes, gaussian_filter

# ════════════════════════════════════════════════════════════
#  CONFIGURARE
# ════════════════════════════════════════════════════════════

CKPT_PATHS = [
    r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v9\fold1_best.pth",
    r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v9\fold2_best.pth",
    r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v9\fold3_best.pth",
]
IMAGES_DIR     = r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\images"
LABELS_DIR     = r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\labels"

DEVICE         = "cuda"
PATCH_SIZE     = 80
THRESHOLD      = 0.78
MIN_COMP_SIZE  = 800
TARGET_SPACING = (1.0, 1.0, 1.0)
CLIP_PCT       = (0.1, 99.9)
USE_TTA        = True
TTA_FLIPS      = [[2],[3],[4],[2,3],[2,4],[3,4]]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# ════════════════════════════════════════════════════════════
#  ARHITECTURA UNetPP_v6
# ════════════════════════════════════════════════════════════

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.amp import autocast
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("PyTorch indisponibil -- DEMO MODE")

if TORCH_OK:
    class ChannelAttention3D(nn.Module):
        def __init__(self, ch, r=8):
            super().__init__()
            mid = max(ch // r, 4)
            self.avg = nn.AdaptiveAvgPool3d(1)
            self.mx  = nn.AdaptiveMaxPool3d(1)
            self.mlp = nn.Sequential(
                nn.Conv3d(ch, mid, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv3d(mid, ch, 1, bias=False),
            )
            self.sig = nn.Sigmoid()
        def forward(self, x):
            return x * self.sig(self.mlp(self.avg(x)) + self.mlp(self.mx(x)))

    class SpatialAttention3D(nn.Module):
        def __init__(self, k=7):
            super().__init__()
            self.conv = nn.Conv3d(2, 1, k, padding=k//2, bias=False)
            self.sig  = nn.Sigmoid()
        def forward(self, x):
            return x * self.sig(self.conv(torch.cat(
                [x.mean(1, keepdim=True), x.max(1, keepdim=True).values], 1)))

    class CBAM3D(nn.Module):
        def __init__(self, ch, r=8):
            super().__init__()
            self.ca = ChannelAttention3D(ch, r)
            self.sa = SpatialAttention3D()
        def forward(self, x):
            return self.sa(self.ca(x))

    def _cb(ic, oc):
        return nn.Sequential(
            nn.Conv3d(ic, oc, 3, padding=1, bias=True),
            nn.InstanceNorm3d(oc, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(oc, oc, 3, padding=1, bias=True),
            nn.InstanceNorm3d(oc, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def _uc(ic, oc):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(ic, oc, 1, bias=False),
        )

    class UNetPP_v6(nn.Module):
        def __init__(self, in_ch=3, use_cbam=True, use_gc=False):
            super().__init__()
            f = [32, 64, 128, 256]; B = 512
            self.use_cbam = use_cbam
            self.enc0 = _cb(in_ch, f[0]); self.enc1 = _cb(f[0], f[1])
            self.enc2 = _cb(f[1], f[2]); self.enc3 = _cb(f[2], f[3])
            self.pool = nn.MaxPool3d(2); self.bn = _cb(f[3], B)
            self.uB3 = _uc(B, f[3]); self.u32 = _uc(f[3], f[2])
            self.u21 = _uc(f[2], f[1]); self.u10 = _uc(f[1], f[0])
            self.x31 = _cb(f[3]*2, f[3]); self.x21 = _cb(f[2]*2, f[2])
            self.x11 = _cb(f[1]*2, f[1]); self.x01 = _cb(f[0]*2, f[0])
            self.x22 = _cb(f[2]*3, f[2]); self.x12 = _cb(f[1]*3, f[1])
            self.x02 = _cb(f[0]*3, f[0]); self.x13 = _cb(f[1]*4, f[1])
            self.x03 = _cb(f[0]*4, f[0]); self.x04 = _cb(f[0]*5, f[0])
            if use_cbam:
                self.cbam0 = CBAM3D(f[0]); self.cbam1 = CBAM3D(f[1])
                self.cbam2 = CBAM3D(f[2]); self.cbam3 = CBAM3D(f[3])
            self.head1 = nn.Conv3d(f[0], 1, 1); self.head2 = nn.Conv3d(f[0], 1, 1)
            self.head3 = nn.Conv3d(f[0], 1, 1); self.head4 = nn.Conv3d(f[0], 1, 1)

        @staticmethod
        def _m(x, ref):
            if x.shape[2:] != ref.shape[2:]:
                x = F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)
            return x

        def forward(self, x):
            m = self._m
            x00 = self.enc0(x); x10 = self.enc1(self.pool(x00))
            x20 = self.enc2(self.pool(x10)); x30 = self.enc3(self.pool(x20))
            b   = self.bn(self.pool(x30))
            s00, s10, s20, s30 = (
                (self.cbam0(x00), self.cbam1(x10), self.cbam2(x20), self.cbam3(x30))
                if self.use_cbam else (x00, x10, x20, x30)
            )
            x31 = self.x31(torch.cat([m(self.uB3(b), s30), s30], 1))
            x21 = self.x21(torch.cat([m(self.u32(x31), s20), s20], 1))
            x11 = self.x11(torch.cat([m(self.u21(x21), s10), s10], 1))
            x01 = self.x01(torch.cat([m(self.u10(x11), s00), s00], 1))
            x22 = self.x22(torch.cat([m(self.u32(x31), s20), s20, x21], 1))
            x12 = self.x12(torch.cat([m(self.u21(x22), s10), s10, x11], 1))
            x02 = self.x02(torch.cat([m(self.u10(x12), s00), s00, x01], 1))
            x13 = self.x13(torch.cat([m(self.u21(x22), s10), s10, x11, x12], 1))
            x03 = self.x03(torch.cat([m(self.u10(x13), s00), s00, x01, x02], 1))
            x04 = self.x04(torch.cat([m(self.u10(x13), s00), s00, x01, x02, x03], 1))
            return [self.head1(x01), self.head2(x02), self.head3(x03), self.head4(x04)]


# ════════════════════════════════════════════════════════════
#  MODEL SINGLETON
# ════════════════════════════════════════════════════════════

_MODELS      = None
_MODELS_INFO = []

def get_models():
    global _MODELS, _MODELS_INFO
    if _MODELS is not None:
        return _MODELS, _MODELS_INFO
    if not TORCH_OK:
        return [], []
    dev = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    models = []; info = []
    for cp in CKPT_PATHS:
        if not os.path.exists(cp):
            print(f"  Lipsa: {cp}"); continue
        try:
            m  = UNetPP_v6(in_ch=3, use_cbam=True).to(dev)
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            m.load_state_dict(ck["model_state"]); m.eval()
            dsc = ck.get("val_dsc", 0.0)
            name = os.path.basename(os.path.dirname(cp) + "/" + os.path.basename(cp))
            models.append(m)
            info.append({"name": os.path.basename(cp), "val_dsc": dsc})
            print(f"  OK {os.path.basename(cp)} val_dsc={dsc:.4f}")
        except Exception as e:
            print(f"  ERR {e}")
    _MODELS = models; _MODELS_INFO = info
    print(f"  {len(models)} modele pe {dev}")
    return models, info


# ════════════════════════════════════════════════════════════
#  PREPROCESSING
# ════════════════════════════════════════════════════════════

def _resample(img, spacing, interp):
    os2 = img.GetSpacing(); sz = img.GetSize()
    nsz = [int(round(sz[i] * os2[i] / spacing[i])) for i in range(3)]
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing(spacing); r.SetSize(nsz)
    r.SetOutputDirection(img.GetDirection()); r.SetOutputOrigin(img.GetOrigin())
    r.SetTransform(sitk.Transform()); r.SetDefaultPixelValue(0); r.SetInterpolator(interp)
    return r.Execute(img)

def _norm(arr):
    lo, hi = np.percentile(arr, CLIP_PCT[0]), np.percentile(arr, CLIP_PCT[1])
    arr = np.clip(arr, lo, hi)
    m = arr > 0; ref = arr[m] if m.sum() > 100 else arr.ravel()
    return ((arr - ref.mean()) / (ref.std() + 1e-8)).astype(np.float32)

def load_ch(path):
    si = sitk.ReadImage(str(path))
    sr = _resample(si, TARGET_SPACING, sitk.sitkLinear)
    a  = sitk.GetArrayFromImage(sr).astype(np.float32)
    while a.ndim > 3: a = a.squeeze(0)
    return _norm(a), sr

def load_mask(path, target_shape):
    si  = sitk.ReadImage(str(path))
    sr  = _resample(si, TARGET_SPACING, sitk.sitkNearestNeighbor)
    arr = sitk.GetArrayFromImage(sr).astype(np.uint8)
    while arr.ndim > 3: arr = arr.squeeze(0)
    arr = (arr > 0).astype(np.uint8)
    if arr.shape != target_shape:
        f = [t/s for t, s in zip(target_shape, arr.shape)]
        arr = (zoom(arr.astype(np.float32), f, order=0) > 0.5).astype(np.uint8)
    return arr

def breast_mask(img, dil=15):
    from scipy import ndimage as ndi
    bm = ndi.binary_fill_holes(img[0] > -0.5)
    return ndi.binary_dilation(
        bm, ndi.generate_binary_structure(3, 1), iterations=dil
    ).astype(np.uint8)

def postprocess(prob, bm=None):
    if bm is not None: prob = prob * bm
    mask = (prob > THRESHOLD).astype(np.uint8)
    if mask.sum() == 0: return mask
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask)
    if n == 0: return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    valid = [(i+1, s) for i, s in enumerate(sizes) if s >= MIN_COMP_SIZE]
    idx = valid[np.argmax([v[1] for v in valid])][0] if valid else int(np.argmax(sizes)) + 1
    out = np.zeros_like(mask); out[lab == idx] = 1
    return out

def dice_score(a, b):
    i = np.logical_and(a > 0, b > 0).sum()
    return float(2 * i / (a.sum() + b.sum() + 1e-8))


# ════════════════════════════════════════════════════════════
#  INFERENTA
# ════════════════════════════════════════════════════════════

def infer_patch(models, patch, dev):
    if not TORCH_OK:
        return np.zeros((PATCH_SIZE,)*3, np.float32)
    with torch.no_grad():
        t   = torch.FloatTensor(patch).unsqueeze(0).to(dev)
        ctx = "cuda" if dev.type == "cuda" else "cpu"
        ps  = None; n = 0
        for m in models:
            with autocast(ctx):
                p = torch.sigmoid(m(t)[-1])
            ps = p.clone() if ps is None else ps + p; n += 1
            if USE_TTA:
                for ax in TTA_FLIPS:
                    with autocast(ctx):
                        pf = torch.sigmoid(torch.flip(m(torch.flip(t, ax))[-1], ax))
                    ps += pf; n += 1
        return (ps / n).squeeze().cpu().numpy()


def sliding_infer(img, models, ps=PATCH_SIZE, callback=None):
    dev = next(models[0].parameters()).device
    C, D, H, W = img.shape
    st = ps // 2
    zs = list(range(0, max(D-ps, 0)+1, st)) or [0]
    ys = list(range(0, max(H-ps, 0)+1, st)) or [0]
    xs = list(range(0, max(W-ps, 0)+1, st)) or [0]
    g  = np.exp(-np.linspace(-1, 1, ps)**2 / 0.5).astype(np.float32)
    g3 = g[:, None, None] * g[None, :, None] * g[None, None, :]
    acc = np.zeros((D, H, W), np.float32)
    cnt = np.zeros_like(acc)
    total = len(zs) * len(ys) * len(xs); done = 0
    step  = max(1, total // 20)
    for z0 in zs:
        z0 = min(z0, max(D-ps, 0))
        for y0 in ys:
            y0 = min(y0, max(H-ps, 0))
            for x0 in xs:
                x0 = min(x0, max(W-ps, 0))
                p  = img[:, z0:z0+ps, y0:y0+ps, x0:x0+ps].copy()
                if p.shape[1:] != (ps, ps, ps):
                    pad = np.zeros((C, ps, ps, ps), np.float32)
                    d, h, w = p.shape[1:]; pad[:, :d, :h, :w] = p; p = pad
                pn = infer_patch(models, p, dev)
                ad, ah, aw = min(ps, D-z0), min(ps, H-y0), min(ps, W-x0)
                pn = pn[:ad, :ah, :aw]; gc = g3[:ad, :ah, :aw]
                acc[z0:z0+ad, y0:y0+ah, x0:x0+aw] += pn * gc
                cnt[z0:z0+ad, y0:y0+ah, x0:x0+aw] += gc
                done += 1
                if callback and (done % step == 0 or done == total):
                    callback(done, total)
    return acc / np.maximum(cnt, 1e-8)


# ════════════════════════════════════════════════════════════
#  VIZUALIZARE  (tema alba)
# ════════════════════════════════════════════════════════════

def norm01(arr):
    m = arr > 0
    p1, p99 = (np.percentile(arr[m], [1, 99]) if m.sum() > 100
               else np.percentile(arr, [1, 99]))
    return np.clip((arr - p1) / (p99 - p1 + 1e-8), 0, 1)


_FACE_DEFS = [
    (( 0,  0,  1), np.array([[1,0,0],[1,1,0],[1,1,1],[1,0,1]], dtype=np.int8)),
    (( 0,  0, -1), np.array([[0,0,0],[0,0,1],[0,1,1],[0,1,0]], dtype=np.int8)),
    (( 0,  1,  0), np.array([[0,1,0],[0,1,1],[1,1,1],[1,1,0]], dtype=np.int8)),
    (( 0, -1,  0), np.array([[0,0,0],[1,0,0],[1,0,1],[0,0,1]], dtype=np.int8)),
    (( 1,  0,  0), np.array([[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=np.int8)),
    ((-1,  0,  0), np.array([[0,0,0],[0,1,0],[1,1,0],[1,0,0]], dtype=np.int8)),
]

def prep_mask_ds(mask, factor):
    if factor < 1.0:
        ds = (zoom(mask.astype(np.float32), factor, order=1) > 0.4).astype(np.uint8)
    else:
        ds = mask.astype(np.uint8)
    if ds.sum() == 0: return ds
    struct = np.ones((3, 3, 3), dtype=bool)
    return binary_fill_holes(binary_closing(ds.astype(bool), struct, iterations=2)).astype(np.uint8)

def adaptive_ds_factor(shape, max_vox=80_000):
    total = shape[0] * shape[1] * shape[2]
    if total == 0: return 0.5
    return max(min(0.5, (max_vox / total) ** (1/3)), 0.15)

def mask_to_voxel_mesh(mask_ds, color_rgb, name, opacity=1.0):
    if mask_ds.sum() < 1: return None
    padded = np.pad(mask_ds.astype(np.uint8), pad_width=1, constant_values=0)
    pZ, pY, pX = np.where(padded > 0)
    if len(pZ) == 0: return None
    all_vx, all_vy, all_vz = [], [], []
    all_ti, all_tj, all_tk = [], [], []
    base = 0
    for (dZ, dY, dX), quad_off in _FACE_DEFS:
        nZ, nY, nX = pZ+dZ, pY+dY, pX+dX
        exposed = padded[nZ, nY, nX] == 0
        eZ, eY, eX = pZ[exposed]-1, pY[exposed]-1, pX[exposed]-1
        n = len(eZ)
        if n == 0: continue
        for oX, oY, oZ in quad_off:
            all_vx.append(eX + oX); all_vy.append(eY + oY); all_vz.append(eZ + oZ)
        idx = np.arange(n, dtype=np.int32)
        v0, v1, v2, v3 = base+idx, base+n+idx, base+2*n+idx, base+3*n+idx
        all_ti.append(v0); all_tj.append(v1); all_tk.append(v2)
        all_ti.append(v0); all_tj.append(v2); all_tk.append(v3)
        base += 4 * n
    if not all_vx: return None
    r, g, b = color_rgb
    return go.Mesh3d(
        x=np.concatenate(all_vx).tolist(),
        y=np.concatenate(all_vy).tolist(),
        z=np.concatenate(all_vz).tolist(),
        i=np.concatenate(all_ti).tolist(),
        j=np.concatenate(all_tj).tolist(),
        k=np.concatenate(all_tk).tolist(),
        color=f"rgb({r},{g},{b})",
        opacity=opacity, name=name, flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.1, roughness=0.9),
        lightposition=dict(x=300, y=400, z=500),
        showlegend=True,
    )


def hg(sl):
    return go.Heatmap(z=sl.tolist(), colorscale="gray",
                      showscale=False, zmin=0, zmax=1)

def ho(sl, r, g, b, alpha=0.70):
    cs = [[0, "rgba(0,0,0,0)"], [0.499, "rgba(0,0,0,0)"],
          [0.5, f"rgba({r},{g},{b},{alpha})"], [1.0, f"rgba({r},{g},{b},{alpha})"]]
    return go.Heatmap(z=sl.astype(float).tolist(), colorscale=cs,
                      showscale=False, zmin=0, zmax=1)


def build_figures(img_arr, pred_arr, expert_arr, filename, dice_val=None):
    img_n  = norm01(img_arr)
    vp     = int(pred_arr.sum())
    ve     = int(expert_arr.sum()) if expert_arr is not None else 0
    has_exp = expert_arr is not None and ve > 0

    if has_exp:
        tp_mask = np.logical_and(pred_arr > 0, expert_arr > 0).astype(np.uint8)
        fp_mask = np.logical_and(pred_arr > 0, expert_arr == 0).astype(np.uint8)
        fn_mask = np.logical_and(pred_arr == 0, expert_arr > 0).astype(np.uint8)
        vtp, vfp, vfn = int(tp_mask.sum()), int(fp_mask.sum()), int(fn_mask.sum())
    else:
        tp_mask = fp_mask = fn_mask = None

    # ── 3D ──────────────────────────────────────────────────
    dice_txt = f"  |  Dice = {dice_val:.3f}" if dice_val is not None else ""
    ds       = adaptive_ds_factor(pred_arr.shape)
    fig3     = go.Figure()

    if has_exp:
        for mask, rgb, lbl in [
            (tp_mask, (0, 180, 90),  f"TP - corect ({vtp})"),
            (fn_mask, (210, 40, 40), f"FN - ratat ({vfn})"),
            (fp_mask, (30, 100, 220),f"FP - gresit ({vfp})"),
        ]:
            mesh = mask_to_voxel_mesh(prep_mask_ds(mask, ds), rgb, lbl)
            if mesh is not None: fig3.add_trace(mesh)
        ax_shape = prep_mask_ds(tp_mask, ds).shape
    else:
        mesh = mask_to_voxel_mesh(prep_mask_ds(pred_arr, ds),
                                   (200, 140, 0), f"Predictie UNet++ ({vp})")
        if mesh is not None: fig3.add_trace(mesh)
        ax_shape = prep_mask_ds(pred_arr, ds).shape

    if not fig3.data:
        fig3.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers+text",
            marker=dict(size=6, color="#888"),
            text=["Nicio predictie"], textposition="top center", showlegend=False))
        ax_shape = pred_arr.shape

    sz, sy, sx = ax_shape
    for lbl, col, xe, ye, ze in [
        ("X", "#cc3333", sx, 0,  0 ),
        ("Y", "#229933", 0,  sy, 0 ),
        ("Z", "#2255bb", 0,  0,  sz),
    ]:
        fig3.add_trace(go.Scatter3d(
            x=[0, xe], y=[0, ye], z=[0, ze],
            mode="lines+text", line=dict(color=col, width=4),
            text=["", lbl],
            textfont=dict(color=col, size=11, family="Arial"),
            textposition="top center", showlegend=False, hoverinfo="skip"))

    ax_cfg = dict(showgrid=True, showbackground=True,
                  backgroundcolor="rgb(235,238,246)",
                  gridcolor="rgba(120,130,180,0.25)",
                  tickfont=dict(color="#94a3b8", size=8))
    title3d = "3D - TP / FP / FN" if has_exp else "3D - Predictie UNet++"
    fig3.update_layout(
        title=dict(text=f"<b>{title3d}</b> -- {filename}{dice_txt}",
                   font=dict(size=12, family="Arial", color="#1e293b"), x=0.5),
        scene=dict(xaxis=dict(**ax_cfg, title="X"),
                   yaxis=dict(**ax_cfg, title="Y"),
                   zaxis=dict(**ax_cfg, title="Z"),
                   aspectmode="data",
                   camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
                   bgcolor="rgb(242,244,250)",
                   domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
        ),
        paper_bgcolor="white",
        font=dict(color="#1e293b", family="Arial"),
        margin=dict(l=0, r=0, t=50, b=0), height=500,
        legend=dict(x=0.01, y=0.99,
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#e2e8f0", borderwidth=1,
                    font=dict(size=11, family="Arial", color="#1e293b"),
                    xanchor="left",
                    yanchor="top",
                    ),
    )

    # ── 2D ──────────────────────────────────────────────────
    pts = np.argwhere(pred_arr > 0)
    if len(pts) > 0:
        cz, cy, cx = int(pts[:,0].mean()), int(pts[:,1].mean()), int(pts[:,2].mean())
    else:
        cz, cy, cx = img_arr.shape[0]//2, img_arr.shape[1]//2, img_arr.shape[2]//2

    planes = [
        ("Axial",   cz, lambda a, s: a[s, :, :]),
        ("Coronal", cy, lambda a, s: a[:, s, :]),
        ("Sagital", cx, lambda a, s: a[:, :, s]),
    ]
    nr = 4 if has_exp else 2
    row_labels = (["MRI original", "Predictie model", "Expert radiolog", "TP / FP / FN"]
                  if has_exp else ["MRI original", "Predictie model"])
    subs = [f"<b>{pn}</b> -- {rl}" for rl in row_labels for pn, _, _ in planes]
    fig2 = make_subplots(rows=nr, cols=3, subplot_titles=subs,
                         horizontal_spacing=0.03, vertical_spacing=0.06)

    for ci, (pn, idx, sl) in enumerate(planes, 1):
        img_sl = sl(img_n, idx)
        ps_sl  = sl(pred_arr, idx)
        fig2.add_trace(hg(img_sl), row=1, col=ci)
        fig2.add_trace(hg(img_sl), row=2, col=ci)
        if ps_sl.sum() > 0:
            fig2.add_trace(ho(ps_sl, 220, 150, 0, 0.75), row=2, col=ci)
        if has_exp:
            es_sl = sl(expert_arr, idx)
            fig2.add_trace(hg(img_sl), row=3, col=ci)
            if es_sl.sum() > 0:
                fig2.add_trace(ho(es_sl, 0, 190, 220, 0.65), row=3, col=ci)
            if ps_sl.sum() > 0:
                fig2.add_trace(ho(ps_sl, 220, 150, 0, 0.25), row=3, col=ci)
            fig2.add_trace(hg(img_sl), row=4, col=ci)
            tp_sl = sl(tp_mask, idx); fp_sl = sl(fp_mask, idx); fn_sl = sl(fn_mask, idx)
            if tp_sl.sum() > 0: fig2.add_trace(ho(tp_sl, 0, 210,  80, 0.80), row=4, col=ci)
            if fp_sl.sum() > 0: fig2.add_trace(ho(fp_sl, 220, 40, 40, 0.80), row=4, col=ci)
            if fn_sl.sum() > 0: fig2.add_trace(ho(fn_sl, 40, 100, 220, 0.80), row=4, col=ci)

    dice_sub = f" | Dice = {dice_val:.3f}" if dice_val is not None else ""
    fig2.update_layout(
        title=dict(text=f"<b>Slice-uri 2D</b> -- centrate pe tumora{dice_sub}",
                   font=dict(size=12, family="Arial", color="#1e293b"), x=0.5),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#1e293b", family="Arial"),
        height=210 * nr + 100,
        margin=dict(l=5, r=5, t=55, b=5),
    )
    for ri in range(1, nr+1):
        for ci in range(1, 4):
            fig2.update_xaxes(showticklabels=False, showgrid=False, row=ri, col=ci)
            fig2.update_yaxes(showticklabels=False, showgrid=False,
                              autorange="reversed", row=ri, col=ci)
    for ann in fig2.layout.annotations:
        ann.font = dict(size=9, color="#475569", family="Arial")

    return pio.to_json(fig3), pio.to_json(fig2), vp, ve


# ════════════════════════════════════════════════════════════
#  TASK MANAGER  (SSE progress)
# ════════════════════════════════════════════════════════════

_tasks = {}

def _task_send(tid, **kwargs):
    if tid in _tasks:
        try:
            _tasks[tid].put_nowait(kwargs)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════
#  PIPELINE  (ruleaza pe thread separat)
# ════════════════════════════════════════════════════════════

def run_pipeline(tid, path0, exp_path, tmp_dir):
    t_start = time.time()

    def log(msg, pct):
        print(f"  [{pct:3d}%] {msg}", flush=True)
        _task_send(tid, log=msg, pct=pct)

    try:
        fname = os.path.basename(path0)
        pid   = fname.replace("_0000.nii.gz", "").replace("_0000.nii", "")

        log("Preprocesare canal 0 (faza pre-contrast)...", 5)
        p0, sr0 = load_ch(path0)

        def find_ch(n):
            for d in [os.path.join(IMAGES_DIR, pid), os.path.dirname(path0)]:
                for ext in [".nii.gz", ".nii"]:
                    p = os.path.join(d, f"{pid}_{n:04d}{ext}")
                    if os.path.exists(p): return p
            return None

        p1r = find_ch(1)
        log("Preprocesare canal 1 (faza post-contrast 1)...", 9)
        p1, _ = load_ch(p1r) if p1r else (p0.copy(), None)

        p2r = find_ch(2)
        log("Preprocesare canal 2 (faza post-contrast 2)...", 13)
        p2, _ = load_ch(p2r) if p2r else (p1.copy(), None)

        img = np.stack([p0, p1, p2], 0)
        C, D, H, W = img.shape
        log(f"Volum resamplat la 1mm isotropic: {D}x{H}x{W} voxeli", 17)

        models, models_info = get_models()
        if models_info:
            dsc_str = "  |  ".join(
                f"fold{i+1}: {mi['val_dsc']:.4f}" for i, mi in enumerate(models_info))
            log(f"{len(models)} modele incarcate  |  val DSC: {dsc_str}", 21)
        else:
            log("Atentie: niciun model gasit!", 21)

        ps  = PATCH_SIZE; st = ps // 2
        zs  = list(range(0, max(D-ps, 0)+1, st)) or [0]
        ys  = list(range(0, max(H-ps, 0)+1, st)) or [0]
        xs  = list(range(0, max(W-ps, 0)+1, st)) or [0]
        n_patches = len(zs) * len(ys) * len(xs)
        n_tta     = 1 + len(TTA_FLIPS) if USE_TTA else 1

        log(f"Sliding window: {n_patches} patch-uri | "
            f"TTA: {n_tta} augmentari/patch | {len(models)} modele", 25)

        def patch_cb(done, total):
            pct = 25 + int(done / total * 55)
            log(f"Inferenta: patch {done}/{total}  ({done*100//total}%)", pct)

        if models and TORCH_OK:
            prob = sliding_infer(img, models, ps, callback=patch_cb)
        else:
            prob = gaussian_filter(img[0], 5)
            prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)

        prob_max = float(prob.max())
        log(f"Probabilitate maxima: {prob_max:.3f}  |  threshold: {THRESHOLD}", 82)

        log("Aplicare breast mask + filtrare componente conexe...", 84)
        bm   = breast_mask(img)
        pred = postprocess(prob, bm).astype(np.uint8)
        vp   = int(pred.sum())
        log(f"Voxeli detectati dupa postprocesare: {vp}", 88)

        expert = None; dv = None
        if exp_path is None:
            for ext in [".nii.gz", ".nii"]:
                ap = os.path.join(LABELS_DIR, pid, f"{pid}_seg{ext}")
                if os.path.exists(ap): exp_path = ap; break
                ap2 = os.path.join(LABELS_DIR, f"{pid}{ext}")
                if os.path.exists(ap2): exp_path = ap2; break

        if exp_path and os.path.exists(exp_path):
            try:
                expert = load_mask(exp_path, (D, H, W))
                dv     = dice_score(pred, expert)
                ve     = int(expert.sum())
                log(f"Expert: {ve} voxeli  |  Dice score: {dv:.4f}", 92)
            except Exception as e:
                log(f"Eroare la incarcarea mastii expert: {e}", 92)

        log("Randare 3D (voxel mesh) si 2D (slice-uri axial/coronal/sagital)...", 95)
        j3, j2, vp, ve = build_figures(p0, pred, expert, fname, dv)

        vtp = vfp = vfn = None
        if expert is not None and ve > 0:
            vtp = int(np.logical_and(pred > 0, expert > 0).sum())
            vfp = int(np.logical_and(pred > 0, expert == 0).sum())
            vfn = int(np.logical_and(pred == 0, expert > 0).sum())

        elapsed = time.time() - t_start
        log(f"Gata!  Timp total: {elapsed:.1f}s", 100)

        _task_send(tid,
            done=True,
            vox_pred=vp, vox_expert=ve,
            vox_tp=vtp, vox_fp=vfp, vox_fn=vfn,
            dice=dv,
            shape=f"{D}x{H}x{W}",
            inference_ms=int(elapsed * 1000),
            fig3_json=j3, fig2_json=j2,
        )

    except Exception as e:
        traceback.print_exc()
        _task_send(tid, error=str(e))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        def cleanup():
            time.sleep(300)
            _tasks.pop(tid, None)
        threading.Thread(target=cleanup, daemon=True).start()


# ════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Niciun fisier MRI uploadat"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Fisier fara nume"}), 400

    tmp_dir  = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, f.filename)
    f.save(tmp_path)

    exp_path = None
    if "expert_file" in request.files:
        ef = request.files["expert_file"]
        if ef.filename:
            exp_path = os.path.join(tmp_dir, ef.filename)
            ef.save(exp_path)

    tid = str(uuid.uuid4())
    _tasks[tid] = queue.Queue()

    threading.Thread(
        target=run_pipeline,
        args=(tid, tmp_path, exp_path, tmp_dir),
        daemon=True,
    ).start()

    return jsonify({"task_id": tid})


@app.route("/progress/<tid>")
def progress(tid):
    def generate():
        if tid not in _tasks:
            yield f"data: {json.dumps({'error': 'Task negasit'})}\n\n"
            return
        q = _tasks[tid]
        while True:
            try:
                msg = q.get(timeout=30)
                yield f"data: {json.dumps(msg)}\n\n"
                if "done" in msg or "error" in msg:
                    break
            except queue.Empty:
                yield "data: {\"ping\": 1}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  MAMA-MIA  |  UNet++ 3D  |  Segmentare tumori san")
    print("="*60)
    print(f"  Device : {DEVICE}")
    print(f"  URL    : http://localhost:5000")
    print("="*60 + "\n")

    # Preincarca modelele la start
    get_models()

    import flask.cli
    flask.cli.show_server_banner = lambda *args: None
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)