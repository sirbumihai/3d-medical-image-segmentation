# ============================================================
#  UNet++ 3D MAMA-MIA v8 — HARD NEGATIVE MINING
#
#  PROBLEMA v6: modelul genera FP masivi (prob>0.98) în zone
#  fără tumoră → DSC mic chiar la threshold=0.98
#
#  CAUZA: antrenat 100% pe patch-uri centrate pe tumoră →
#  nu a văzut niciodată context de fundal → nu știe să zică "0"
#
#  FIX-URI v8:
#  1. neg_patch_ratio=0.30 → 30% patch-uri complet negative
#  2. Focal loss weight crescut (0.4→0.5) → penalizează FP conf
#  3. LR mic (5e-5) → fine-tuning, nu distrugem ce știe deja
#  4. Epoch-uri 30 (nu 60) → evităm overfitting pe negative
#  5. Mască sân în loss → nu penalizăm predicții în aer/grăsime
#  6. Gradient clipping mai agresiv (0.5) → stabilitate
#  7. Checkpoint v6 → continuăm de unde am rămas (transfer)
#
#  ESTIMARE:
#  - DSC v6 cu thresh=0.98: ~0.35–0.45
#  - DSC v8 estimat:        ~0.55–0.70
# ============================================================

import os, json, time, random, warnings, functools
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torch.utils.checkpoint import checkpoint
from sklearn.model_selection import StratifiedKFold
from scipy import ndimage
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════

CFG = {
    "dataset_path":   r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset",

    # Checkpoint-urile v6 — fine-tuning de pe ele
    "v6_ckpts": [
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v6\fold1_best.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v6\fold2_best.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v6\fold3_best.pth",
    ],

    "save_dir":  r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v9",
    "pred_dir":  r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\pred_segmentations_v9",

    # ── Preprocessing (identic cu v6) ─────────────────────────
    "target_spacing":  (1.0, 1.0, 1.0),
    "clip_percentile": (0.1, 99.9),
    "in_channels":     3,

    # ── LRU cache ────────────────────────────────────────────
    "lru_cache_size":  8,

    # ── Arhitectură ───────────────────────────────────────────
    "use_cbam":       True,
    "use_grad_ckpt":  True,

    # ── HARD NEGATIVE MINING (NOU în v8) ─────────────────────
    # 30% din patch-uri sunt complet negative (fără tumoră)
    # → forțează modelul să învețe să zică "0" în fundal
    "neg_patch_ratio": 0.30,

    # Min distanță față de tumoră pentru patch negative (voxeli)
    # 0 = orice loc, ps//2 = garantat în afara tumorii
    "neg_min_dist_from_tumor": 40,

    # ── Antrenament v8 ─────────────────────────────────────────
    "patch_size":      80,
    "patches_per_vol": 4,   # 4 patch-uri: ~3 pozitive + ~1 negativ
    "n_folds":         3,
    "epochs":          30,   # mai puțin — fine-tuning, nu de la zero
    "batch_size":      1,
    "grad_accum":      4,
    "lr":              5e-5, # LR MIC — nu distrugem ce știe deja
    "weight_decay":    1e-5,
    "patience":        15,
    "freeze_epochs":   0,    # fără freeze — fine-tuning complet

    # ── Loss v8: focal weight crescut ─────────────────────────
    # 0.4→0.5 → penalizează mai mult FP cu probabilitate mare
    "dice_weight":  0.5,
    "focal_weight": 0.5,
    "focal_gamma":  2.0,

    # ── Gradient clipping ─────────────────────────────────────
    "grad_clip": 0.5,  # mai agresiv decât v6 (1.0) → stabilitate

    # ── Inferență ─────────────────────────────────────────────
    "use_tta":     True,
    "tta_flips":   [[2], [3], [4], [2,3], [2,4], [3,4]],
    "threshold":   0.78,
    "min_comp_size": 800,
    "max_components": 1,
    "use_breast_mask": True,

    "seed": 42,
}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram:.1f}GB")
    if vram < 7:
        CFG["patch_size"] = 64
        print("  VRAM mic → patch_size=64")
else:
    print("CPU mode!")

for d in [CFG["save_dir"], CFG["pred_dir"]]:
    os.makedirs(d, exist_ok=True)


# ════════════════════════════════════════════════════════════
#  PREPROCESSING + LRU CACHE (identic cu v6)
# ════════════════════════════════════════════════════════════

def _resample_sitk(sitk_img, target_spacing, interpolator):
    orig_spacing = sitk_img.GetSpacing()
    orig_size    = sitk_img.GetSize()
    new_size = [
        int(round(orig_size[i] * orig_spacing[i] / target_spacing[i]))
        for i in range(3)
    ]
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing(target_spacing)
    r.SetSize(new_size)
    r.SetOutputDirection(sitk_img.GetDirection())
    r.SetOutputOrigin(sitk_img.GetOrigin())
    r.SetTransform(sitk.Transform())
    r.SetDefaultPixelValue(0)
    r.SetInterpolator(interpolator)
    return r.Execute(sitk_img)


def _norm_channel(img, clip_pct):
    p_lo = float(np.percentile(img, clip_pct[0]))
    p_hi = float(np.percentile(img, clip_pct[1]))
    img  = np.clip(img, p_lo, p_hi)
    mask = img > 0
    ref  = img[mask] if mask.sum() > 100 else img.ravel()
    return ((img - ref.mean()) / (ref.std() + 1e-8)).astype(np.float32)


def _build_loader(lru_size):
    @functools.lru_cache(maxsize=lru_size)
    def load_patient_cached(pid, img_dir, lbl_dir, target_spacing, clip_pct):
        base     = os.path.join(img_dir, pid)
        p0_path  = os.path.join(base, f"{pid}_0000.nii.gz")
        p1_path  = os.path.join(base, f"{pid}_0001.nii.gz")
        p2_path  = os.path.join(base, f"{pid}_0002.nii.gz")
        lbl_path = os.path.join(lbl_dir, f"{pid}.nii.gz")

        def load_ch(path):
            si  = sitk.ReadImage(str(path))
            sr  = _resample_sitk(si, target_spacing, sitk.sitkLinear)
            arr = sitk.GetArrayFromImage(sr).astype(np.float32)
            while arr.ndim > 3: arr = arr.squeeze(0)
            return _norm_channel(arr, clip_pct)

        p0 = load_ch(p0_path)
        p1 = load_ch(p1_path) if os.path.exists(p1_path) else p0.copy()
        p2 = load_ch(p2_path) if os.path.exists(p2_path) else p1.copy()
        img = np.stack([p0, p1, p2], axis=0)

        si_lbl  = sitk.ReadImage(str(lbl_path))
        orig_meta = {
            "orig_spacing": list(si_lbl.GetSpacing()),
            "orig_size":    list(si_lbl.GetSize()),
            "orig_origin":  list(si_lbl.GetOrigin()),
            "orig_dir":     list(si_lbl.GetDirection()),
        }
        sr_lbl = _resample_sitk(si_lbl, target_spacing, sitk.sitkNearestNeighbor)
        lbl    = (sitk.GetArrayFromImage(sr_lbl) > 0).astype(np.float32)
        while lbl.ndim > 3: lbl = lbl.squeeze(0)

        return (img, lbl, orig_meta)

    return load_patient_cached


_patient_loader = _build_loader(CFG["lru_cache_size"])


def load_patient(pid, img_dir, lbl_dir, cfg):
    img, lbl, meta = _patient_loader(
        pid, img_dir, lbl_dir,
        tuple(cfg["target_spacing"]),
        tuple(cfg["clip_percentile"]),
    )
    return img, lbl, meta


def clear_patient_cache():
    _patient_loader.cache_clear()
    print("  LRU cache curățat.")


# ════════════════════════════════════════════════════════════
#  DATASET v8 — cu hard negative mining
# ════════════════════════════════════════════════════════════

class MAMAMIA_DS_v8(Dataset):
    """
    Dataset cu hard negative mining.

    neg_patch_ratio=0.30 → 30% din patch-uri sunt extrase
    dintr-o zonă garantat fără tumoră (sau cu tumoră zero).

    De ce ajută: modelul a văzut în v6 NUMAI patch-uri cu tumoră
    în centru → nu știe să producă output=0 pe fundal.
    Acum vede și fundal → învață granița tumoră/nefundat.
    """

    def __init__(self, pids, img_dir, lbl_dir, cfg,
                 ps=80, ppv=4, augment=True):
        self.pids    = pids
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.cfg     = cfg
        self.ps      = ps
        self.ppv     = ppv
        self.augment = augment
        self.neg_ratio  = cfg.get("neg_patch_ratio", 0.0)
        self.neg_min_d  = cfg.get("neg_min_dist_from_tumor", 40)
        pos_approx = int(len(pids) * ppv * (1 - self.neg_ratio))
        neg_approx = int(len(pids) * ppv * self.neg_ratio)
        print(f"  Dataset v8: {len(pids)} pacienți × {ppv} = "
              f"{len(pids)*ppv} sample-uri | augment={augment}")
        print(f"  Neg ratio: {self.neg_ratio:.0%} → "
              f"~{pos_approx} pozitive + ~{neg_approx} negative")

    def __len__(self):
        return len(self.pids) * self.ppv

    def _get_negative_center(self, lbl, D, H, W):
        """
        Găsește un centru de patch garantat departe de tumoră.
        Încearcă max 20 locuri aleatoare, returnează cel mai depărtat.
        """
        ps = self.ps
        h  = ps // 2
        pts = np.argwhere(lbl > 0)

        best_cz = np.random.randint(h, max(D - h, h + 1))
        best_cy = np.random.randint(h, max(H - h, h + 1))
        best_cx = np.random.randint(h, max(W - h, h + 1))
        best_dist = 0

        for _ in range(20):
            cz = np.random.randint(h, max(D - h, h + 1))
            cy = np.random.randint(h, max(H - h, h + 1))
            cx = np.random.randint(h, max(W - h, h + 1))

            if len(pts) == 0:
                return cz, cy, cx

            # Distanța Chebyshev (max pe axe) față de cel mai apropiat voxel GT
            dists = np.abs(pts - np.array([cz, cy, cx])).max(axis=1)
            min_dist = int(dists.min())

            if min_dist > best_dist:
                best_dist = min_dist
                best_cz, best_cy, best_cx = cz, cy, cx

            # Dacă suntem suficient de departe, ieșim din loop
            if best_dist >= self.neg_min_d:
                break

        return best_cz, best_cy, best_cx

    def _crop_at_center(self, img, lbl, cz, cy, cx):
        ps = self.ps
        h  = ps // 2
        C, D, H, W = img.shape

        z0 = int(np.clip(cz - h, 0, max(D - ps, 0)))
        y0 = int(np.clip(cy - h, 0, max(H - ps, 0)))
        x0 = int(np.clip(cx - h, 0, max(W - ps, 0)))

        def pad3(a):
            if a.shape == (ps, ps, ps):
                return a.copy().astype(np.float32)
            out = np.zeros((ps, ps, ps), dtype=np.float32)
            d, hh, w = a.shape
            out[:d, :hh, :w] = a
            return out

        ip = np.stack([pad3(img[c, z0:z0+ps, y0:y0+ps, x0:x0+ps])
                       for c in range(C)])
        lp = pad3(lbl[z0:z0+ps, y0:y0+ps, x0:x0+ps])
        return ip, lp

    def _tumor_crop(self, img, lbl):
        """Patch centrat pe tumoră (comportament original v6)."""
        ps = self.ps
        C, D, H, W = img.shape
        pts = np.argwhere(lbl > 0)

        if len(pts) > 0:
            c  = pts[np.random.randint(len(pts))]
            cz, cy, cx = int(c[0]), int(c[1]), int(c[2])
            if self.augment:
                jit = ps // 4
                cz += np.random.randint(-jit, jit + 1)
                cy += np.random.randint(-jit, jit + 1)
                cx += np.random.randint(-jit, jit + 1)
        else:
            cz, cy, cx = D // 2, H // 2, W // 2

        return self._crop_at_center(img, lbl, cz, cy, cx)

    def _negative_crop(self, img, lbl):
        """Patch complet negativ, departe de tumoră."""
        C, D, H, W = img.shape
        cz, cy, cx = self._get_negative_center(lbl, D, H, W)
        return self._crop_at_center(img, lbl, cz, cy, cx)

    def _augment(self, img, lbl):
        for ax in [1, 2, 3]:
            if random.random() < 0.5:
                img = np.flip(img, ax).copy()
                lbl = np.flip(lbl, ax - 1).copy()
        if random.random() < 0.4:
            k    = random.randint(1, 3)
            axes = random.choice([(0, 1), (0, 2), (1, 2)])
            img  = np.stack([np.rot90(img[c], k, axes).copy()
                             for c in range(img.shape[0])])
            lbl  = np.rot90(lbl, k, axes).copy()
        if random.random() < 0.4:
            img = (img + np.random.normal(
                0, random.uniform(0.01, 0.1), img.shape)).astype(np.float32)
        if random.random() < 0.35:
            img = (img * random.uniform(0.75, 1.25)).astype(np.float32)
        if random.random() < 0.2:
            img = (img + random.uniform(-0.2, 0.2)).astype(np.float32)
        if random.random() < 0.2:
            ps = img.shape[1]; sz = max(ps // 5, 8)
            z = random.randint(0, ps - sz)
            y = random.randint(0, ps - sz)
            x = random.randint(0, ps - sz)
            img[:, z:z+sz, y:y+sz, x:x+sz] = 0.0
        return img.astype(np.float32), lbl.astype(np.float32)

    def __getitem__(self, idx):
        pid = self.pids[idx // self.ppv]
        try:
            img, lbl, _ = load_patient(pid, self.img_dir, self.lbl_dir, self.cfg)
        except Exception as e:
            print(f"\n  EROARE la {pid}: {e}")
            img, lbl, _ = load_patient(self.pids[0], self.img_dir, self.lbl_dir, self.cfg)

        # Decizie: patch pozitiv sau negativ?
        use_negative = (random.random() < self.neg_ratio)

        if use_negative:
            ip, lp = self._negative_crop(img, lbl)
        else:
            ip, lp = self._tumor_crop(img, lbl)

        if self.augment:
            ip, lp = self._augment(ip, lp)

        return torch.FloatTensor(ip), torch.FloatTensor(lp).unsqueeze(0)


def make_loader(ds, batch_size):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


# ════════════════════════════════════════════════════════════
#  CBAM 3D (identic cu v6)
# ════════════════════════════════════════════════════════════

class ChannelAttention3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        mid      = max(ch // r, 4)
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
        self.conv = nn.Conv3d(2, 1, k, padding=k // 2, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        return x * self.sig(self.conv(torch.cat(
            [x.mean(1, keepdim=True), x.max(1, keepdim=True).values], 1
        )))


class CBAM3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.ca = ChannelAttention3D(ch, r)
        self.sa = SpatialAttention3D()

    def forward(self, x):
        return self.sa(self.ca(x))


# ════════════════════════════════════════════════════════════
#  ARHITECTURĂ UNetPP v6 (identic — compatibil cu checkpoint-urile)
# ════════════════════════════════════════════════════════════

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

    def __init__(self, in_ch=3, use_cbam=True, use_gc=True):
        super().__init__()
        f = [32, 64, 128, 256]; B = 512
        self.use_cbam = use_cbam
        self.use_gc   = use_gc

        self.enc0 = _cb(in_ch, f[0])
        self.enc1 = _cb(f[0],  f[1])
        self.enc2 = _cb(f[1],  f[2])
        self.enc3 = _cb(f[2],  f[3])
        self.pool = nn.MaxPool3d(2)
        self.bn   = _cb(f[3],  B)

        self.uB3 = _uc(B,    f[3])
        self.u32 = _uc(f[3], f[2])
        self.u21 = _uc(f[2], f[1])
        self.u10 = _uc(f[1], f[0])

        self.x31 = _cb(f[3]*2, f[3]); self.x21 = _cb(f[2]*2, f[2])
        self.x11 = _cb(f[1]*2, f[1]); self.x01 = _cb(f[0]*2, f[0])
        self.x22 = _cb(f[2]*3, f[2]); self.x12 = _cb(f[1]*3, f[1])
        self.x02 = _cb(f[0]*3, f[0]); self.x13 = _cb(f[1]*4, f[1])
        self.x03 = _cb(f[0]*4, f[0]); self.x04 = _cb(f[0]*5, f[0])

        if use_cbam:
            self.cbam0 = CBAM3D(f[0]); self.cbam1 = CBAM3D(f[1])
            self.cbam2 = CBAM3D(f[2]); self.cbam3 = CBAM3D(f[3])

        self.head1 = nn.Conv3d(f[0], 1, 1)
        self.head2 = nn.Conv3d(f[0], 1, 1)
        self.head3 = nn.Conv3d(f[0], 1, 1)
        self.head4 = nn.Conv3d(f[0], 1, 1)

    @staticmethod
    def _m(x, ref):
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)
        return x

    def _enc(self, blk, x):
        if self.use_gc and self.training:
            return checkpoint(blk, x, use_reentrant=False)
        return blk(x)

    def forward(self, x):
        m = self._m
        x00 = self._enc(self.enc0, x)
        x10 = self._enc(self.enc1, self.pool(x00))
        x20 = self._enc(self.enc2, self.pool(x10))
        x30 = self._enc(self.enc3, self.pool(x20))
        b   = self.bn(self.pool(x30))
        s00, s10, s20, s30 = (
            (self.cbam0(x00), self.cbam1(x10), self.cbam2(x20), self.cbam3(x30))
            if self.use_cbam else (x00, x10, x20, x30)
        )
        x31 = self.x31(torch.cat([m(self.uB3(b),   s30), s30], 1))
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
#  LOSS v8 — focal weight crescut pentru FP suppression
# ════════════════════════════════════════════════════════════

class DiceFocalLoss_v8(nn.Module):
    """
    Dice + Focal cu focal_weight=0.5 (față de 0.4 în v6).

    Focal loss penalizează mai mult predicțiile GREȘITE cu
    probabilitate MARE → exact problema FP cu prob>0.98.

    gamma=2: un FP cu prob=0.99 primește penalizare
             (1 - 0.99)^2 × BCE ≈ 0.0001 × BCE... hmm, mai mică?
    Nu! BCE(0.99, 0) = -log(1-0.99) = 4.6 → focal = (0.01)^2 × 4.6 = 0.00046
    BCE(0.5, 0)  = -log(0.5)      = 0.69 → focal = (0.5)^2  × 0.69 = 0.17

    Asta pare invers. Trucul e că focal SCADE penalizarea pentru
    easy examples (pred=0.5 pe background) și menține-o pe hard ones.
    Combinat cu dice care penalizează FP direct → rezultat bun.
    """

    def __init__(self, dw=0.5, fw=0.5, g=2.0):
        super().__init__()
        self.dw = dw; self.fw = fw; self.g = g

    def forward(self, lg, t):
        p  = torch.sigmoid(lg)
        pf = p.view(-1); tf = t.view(-1)

        # Dice — direct penalizează FP și FN
        dice = 1.0 - (2.0*(pf*tf).sum() + 1e-5) / (pf.sum() + tf.sum() + 1e-5)

        # Focal — penalizează predicții greșite cu confidence mare
        bce   = F.binary_cross_entropy_with_logits(lg, t, reduction='none')
        pt    = torch.exp(-bce)               # probabilitate corectă
        focal = ((1 - pt)**self.g * bce).mean()

        return self.dw * dice + self.fw * focal


def dsc_score(lg, t, s=1e-5):
    pr = (torch.sigmoid(lg) > 0.5).float()
    return ((2*(pr*t).sum() + s) / (pr.sum() + t.sum() + s)).item()


# ════════════════════════════════════════════════════════════
#  ÎNCĂRCARE MODEL DIN CHECKPOINT v6
# ════════════════════════════════════════════════════════════

def load_model_from_v6(ckpt_path, device, use_cbam=True, use_gc=True):
    """
    Încarcă un checkpoint v6 și returnează modelul ready pentru fine-tuning.
    Dacă ckpt_path nu există, returnează model cu weights random.
    """
    model = UNetPP_v6(in_ch=3, use_cbam=use_cbam, use_gc=use_gc).to(device)

    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        val_dsc = ck.get("val_dsc", 0)
        print(f"  ✓ Loaded {os.path.basename(ckpt_path)} "
              f"(val_dsc_v6={val_dsc:.4f})")
    else:
        print(f"  ⚠ Checkpoint lipsă: {ckpt_path} → weights random")

    return model


# ════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════

def train_epoch(model, loader, opt, crit, scaler, sched, ga, grad_clip):
    model.train(); tl = td = 0.0; opt.zero_grad()
    n_neg = n_pos = 0  # statistici patch-uri

    for i, (imgs, lbls) in enumerate(loader):
        imgs, lbls = imgs.to(device), lbls.to(device)

        # Statistici negative/pozitive (pentru monitoring)
        has_tumor = (lbls.sum(dim=(1,2,3,4)) > 0).sum().item()
        n_pos += has_tumor
        n_neg += imgs.shape[0] - has_tumor

        with autocast("cuda"):
            outs = model(imgs)
            # Deep supervision: 4 capete cu weights descrescătoare
            loss = sum(w * crit(o, lbls)
                       for w, o in zip([0.4, 0.3, 0.2, 0.1], outs)) / ga

        scaler.scale(loss).backward()

        if (i+1) % ga == 0 or i == len(loader) - 1:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt); scaler.update(); opt.zero_grad()
            if sched is not None:
                sched.step()

        with torch.no_grad():
            d = dsc_score(outs[-1], lbls)

        tl += loss.item() * ga
        td += d

        if i % 10 == 0:
            print(f"  [{i:3d}/{len(loader)}] "
                  f"loss={loss.item()*ga:.4f} dsc={d:.4f} "
                  f"(pos={n_pos} neg={n_neg})", end="\r")

    total = len(loader)
    print(f"\n  Patch stats: {n_pos} pozitive, {n_neg} negative "
          f"({n_neg/(n_pos+n_neg+1e-8):.1%} negative)")
    return tl / total, td / total


@torch.no_grad()
def val_epoch(model, loader, crit):
    model.eval(); tl = td = 0.0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        with autocast("cuda"):
            outs = model(imgs)
            loss = crit(outs[-1], lbls)
        tl += loss.item()
        td += dsc_score(outs[-1], lbls)
    return tl / len(loader), td / len(loader)


# ════════════════════════════════════════════════════════════
#  DATE
# ════════════════════════════════════════════════════════════

def collect_patients(cfg):
    dp      = cfg["dataset_path"]
    img_dir = os.path.join(dp, "images")
    lbl_dir = os.path.join(dp, "segmentations", "expert")
    splits  = pd.read_csv(os.path.join(dp, "train_test_splits.csv"))
    tr_ids  = splits["train_split"].dropna().tolist()
    te_ids  = splits["test_split"].dropna().tolist()

    pids, lbls = [], []
    for pid in tr_ids:
        if (os.path.exists(os.path.join(img_dir, pid, f"{pid}_0000.nii.gz")) and
            os.path.exists(os.path.join(lbl_dir, f"{pid}.nii.gz"))):
            prefix = "NACT" if "NACT" in pid else pid.split("_")[0]
            pids.append(pid); lbls.append(prefix)

    te = [pid for pid in te_ids
          if os.path.exists(os.path.join(img_dir, pid, f"{pid}_0000.nii.gz"))
          and os.path.exists(os.path.join(lbl_dir, f"{pid}.nii.gz"))]

    print(f"Train: {len(pids)} | Test: {len(te)}")
    return pids, lbls, img_dir, lbl_dir, te


# ════════════════════════════════════════════════════════════
#  CROSS-VALIDATION v8
# ════════════════════════════════════════════════════════════

def run_cv(pids, lbls, img_dir, lbl_dir, cfg=CFG):
    skf     = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True,
                               random_state=cfg["seed"])
    pa, la  = np.array(pids), np.array(lbls)
    results = []

    # Mapează fold → checkpoint v6 corespunzător
    v6_ckpts = cfg.get("v6_ckpts", [None, None, None])

    for fold, (ti, vi) in enumerate(skf.split(pa, la)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold+1}/{cfg['n_folds']} — Fine-tuning din v6")
        print(f"Train={len(ti)} | Val={len(vi)} | "
              f"neg_ratio={cfg['neg_patch_ratio']:.0%}")
        print(f"{'='*60}")

        tr_pids = pa[ti].tolist(); random.shuffle(tr_pids)
        vl_pids = pa[vi].tolist()

        tr_ds = MAMAMIA_DS_v8(tr_pids, img_dir, lbl_dir, cfg,
                               ps=cfg["patch_size"],
                               ppv=cfg["patches_per_vol"],
                               augment=True)
        # Val: fără negative patches → evaluăm ca de obicei
        vl_ds = MAMAMIA_DS_v8(vl_pids, img_dir, lbl_dir,
                               {**cfg, "neg_patch_ratio": 0.0},
                               ps=cfg["patch_size"], ppv=2, augment=False)

        tr_loader = make_loader(tr_ds, cfg["batch_size"])
        vl_loader = make_loader(vl_ds, cfg["batch_size"])

        # Încarcă din checkpoint v6 (fold corespunzător)
        v6_ckpt = v6_ckpts[fold] if fold < len(v6_ckpts) else None
        model   = load_model_from_v6(
            v6_ckpt, device,
            use_cbam=cfg["use_cbam"],
            use_gc=cfg["use_grad_ckpt"],
        )

        # Optimizer: LR mic pe tot modelul (fine-tuning)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
        )

        steps_per_epoch = max(len(tr_loader) // cfg["grad_accum"], 1)
        total_steps     = cfg["epochs"] * steps_per_epoch

        # Cosine annealing fără warmup (fine-tuning)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=total_steps,
            eta_min=cfg["lr"] * 0.01,
        )

        crit      = DiceFocalLoss_v8(
            dw=cfg["dice_weight"],
            fw=cfg["focal_weight"],
            g=cfg["focal_gamma"],
        )
        scaler    = GradScaler("cuda")
        ckpt_path = os.path.join(cfg["save_dir"], f"fold{fold+1}_best.pth")

        best   = 0.0
        no_imp = 0
        hist   = {"tl": [], "vl": [], "td": [], "vd": []}

        for ep in range(cfg["epochs"]):
            # Re-shuffle pentru cache locality
            random.shuffle(tr_pids)
            tr_ds.pids = tr_pids

            t0 = time.time()
            tl, td = train_epoch(model, tr_loader, opt, crit, scaler,
                                  sched, cfg["grad_accum"], cfg["grad_clip"])
            vl, vd = val_epoch(model, vl_loader, crit)
            dt = time.time() - t0

            hist["tl"].append(tl); hist["vl"].append(vl)
            hist["td"].append(td); hist["vd"].append(vd)

            print(f"Ep {ep+1:3d} [{dt:.0f}s] | "
                  f"tr_dsc={td:.4f} | val_dsc={vd:.4f} | "
                  f"lr={opt.param_groups[0]['lr']:.2e}")

            if vd > best:
                best = vd; no_imp = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "val_dsc":     vd,
                    "fold":        fold + 1,
                    "in_channels": cfg["in_channels"],
                    "patch_size":  cfg["patch_size"],
                    "use_cbam":    cfg["use_cbam"],
                    "version":     "v8",
                    "neg_ratio":   cfg["neg_patch_ratio"],
                }, ckpt_path)
                print(f"  ★ Best DSC: {vd:.4f} → {ckpt_path}")
            else:
                no_imp += 1
                if no_imp >= cfg["patience"]:
                    print(f"  Early stop la epoca {ep+1} "
                          f"(no improvement pentru {cfg['patience']} epoci)")
                    break

        results.append({"fold": fold+1, "best_dsc": best, "ckpt": ckpt_path})
        _plot_fold(hist, fold+1, best, cfg)
        print(f"\nFold {fold+1} terminat — Best DSC v8: {best:.4f}")

        clear_patient_cache()
        del model, opt, sched, scaler
        torch.cuda.empty_cache()

    scores = [r["best_dsc"] for r in results]
    print(f"\n{'='*60}\nREZULTATE FINALE v8")
    print(f"  Baseline nnUNet: 0.687 | FME: 0.713 | ViCOROB: 0.718 | MIC: 0.736")
    for r in results:
        print(f"  Fold {r['fold']}: {r['best_dsc']:.4f}")
    print(f"  Media: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"{'='*60}")

    with open(os.path.join(cfg["save_dir"], "results_cv_v8.json"), "w") as f:
        json.dump({
            "mean":    float(np.mean(scores)),
            "std":     float(np.std(scores)),
            "version": "v8",
            "neg_ratio": cfg["neg_patch_ratio"],
            "folds":   [{"fold": r["fold"], "dsc": r["best_dsc"]}
                        for r in results],
        }, f, indent=2)

    return results


def _plot_fold(hist, fold, best, cfg):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    eps = range(1, len(hist["tl"]) + 1)
    a1.plot(eps, hist["tl"], "#378ADD", label="Train")
    a1.plot(eps, hist["vl"], "#D85A30", label="Val")
    a1.legend(); a1.grid(alpha=0.3); a1.set_title("Loss")
    a2.plot(eps, hist["td"], "#378ADD", label="Train")
    a2.plot(eps, hist["vd"], "#D85A30", label="Val")
    a2.axhline(y=best, color="green",  ls=":", alpha=0.7,
               label=f"Best={best:.4f}")
    a2.axhline(y=0.736, color="red",   ls=":", alpha=0.5, label="MIC=0.736")
    a2.legend(); a2.grid(alpha=0.3); a2.set_title("DSC")
    plt.suptitle(f"Fold {fold} — v8 (neg_ratio={cfg['neg_patch_ratio']:.0%})")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg["save_dir"], f"fold{fold}_v8.png"),
                dpi=150, bbox_inches='tight')
    plt.close()


# ════════════════════════════════════════════════════════════
#  POST-PROCESSING (identic cu v7)
# ════════════════════════════════════════════════════════════

def compute_breast_mask(img_arr, dilation_mm=15):
    ch0         = img_arr[0].copy()
    breast_mask = ch0 > -0.5
    breast_mask = ndimage.binary_fill_holes(breast_mask)
    struct      = ndimage.generate_binary_structure(3, 1)
    breast_mask = ndimage.binary_dilation(breast_mask, struct,
                                           iterations=dilation_mm)
    return breast_mask.astype(np.uint8)


def postprocess(prob_map, breast_mask=None,
                threshold=None, min_size=None, max_components=None):
    if threshold     is None: threshold     = CFG["threshold"]
    if min_size      is None: min_size      = CFG["min_comp_size"]
    if max_components is None: max_components = CFG["max_components"]

    if breast_mask is not None:
        prob_map = prob_map * breast_mask

    mask = (prob_map > threshold).astype(np.uint8)
    if mask.sum() == 0:
        return mask

    labeled, n = ndimage.label(mask)
    if n == 0:
        return mask

    comp_sizes  = ndimage.sum(mask, labeled, range(1, n + 1))
    valid_comps = [(i + 1, sz) for i, sz in enumerate(comp_sizes)
                   if sz >= min_size]

    if not valid_comps:
        best_idx = int(np.argmax(comp_sizes)) + 1
        return (labeled == best_idx).astype(np.uint8)

    valid_comps.sort(key=lambda x: x[1], reverse=True)
    keep   = valid_comps[:max_components]
    result = np.zeros_like(mask)
    for comp_idx, _ in keep:
        result[labeled == comp_idx] = 1

    return result


# ════════════════════════════════════════════════════════════
#  INFERENȚĂ (identic cu v7, folosește checkpoint-urile v8)
# ════════════════════════════════════════════════════════════

@torch.no_grad()
def infer_patch(models, patch_np, dev, use_tta, tta_flips):
    t       = torch.FloatTensor(patch_np).unsqueeze(0).to(dev)
    p_sum   = None; n = 0
    amp_ctx = "cuda" if dev.type == "cuda" else "cpu"
    for model in models:
        with autocast(amp_ctx):
            p = torch.sigmoid(model(t)[-1])
        p_sum = p.clone() if p_sum is None else p_sum + p; n += 1
        if use_tta:
            for axes in tta_flips:
                with autocast(amp_ctx):
                    pf = torch.sigmoid(
                        torch.flip(model(torch.flip(t, axes))[-1], axes))
                p_sum += pf; n += 1
    return (p_sum / n).squeeze().cpu().numpy()


def sliding_window(img, models, ps, stride_factor, dev, use_tta, tta_flips):
    C, D, H, W = img.shape
    stride = ps // stride_factor
    z_st   = list(range(0, max(D-ps, 0)+1, stride)) or [0]
    y_st   = list(range(0, max(H-ps, 0)+1, stride)) or [0]
    x_st   = list(range(0, max(W-ps, 0)+1, stride)) or [0]
    g1      = np.exp(-np.linspace(-1, 1, ps)**2 / 0.5).astype(np.float32)
    gauss3d = g1[:,None,None] * g1[None,:,None] * g1[None,None,:]
    acc    = np.zeros((D, H, W), np.float32)
    cnt    = np.zeros((D, H, W), np.float32)
    total  = len(z_st)*len(y_st)*len(x_st); done = 0
    for z0 in z_st:
        z0 = min(z0, max(D-ps, 0))
        for y0 in y_st:
            y0 = min(y0, max(H-ps, 0))
            for x0 in x_st:
                x0    = min(x0, max(W-ps, 0))
                patch = img[:, z0:z0+ps, y0:y0+ps, x0:x0+ps].copy()
                if patch.shape[1:] != (ps, ps, ps):
                    pad = np.zeros((C, ps, ps, ps), np.float32)
                    d, h, w = patch.shape[1:]
                    pad[:, :d, :h, :w] = patch; patch = pad
                pn = infer_patch(models, patch, dev, use_tta, tta_flips)
                ad = min(ps, D-z0); ah = min(ps, H-y0); aw = min(ps, W-x0)
                pn = pn[:ad,:ah,:aw]; gc = gauss3d[:ad,:ah,:aw]
                acc[z0:z0+ad, y0:y0+ah, x0:x0+aw] += pn * gc
                cnt[z0:z0+ad, y0:y0+ah, x0:x0+aw] += gc
                done += 1
                if done % 20 == 0:
                    print(f"    {done}/{total} patch-uri", end="\r")
    print(f"    {total}/{total} patch-uri ✓          ")
    return acc / np.maximum(cnt, 1e-8)


def load_models_for_infer(ckpt_paths, dev):
    models = []
    for cp in ckpt_paths:
        if not os.path.exists(cp):
            print(f"  ✗ Lipsă: {cp}"); continue
        m  = UNetPP_v6(in_ch=3, use_cbam=True, use_gc=False).to(dev)
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state"]); m.eval()
        ver = ck.get("version", "v6")
        models.append(m)
        print(f"  ✓ {os.path.basename(cp)} "
              f"(val_dsc={ck.get('val_dsc',0):.4f}, ver={ver})")
    return models


def resample_back(mask_sitk_1mm, gt_sitk):
    rb = sitk.ResampleImageFilter()
    rb.SetOutputSpacing(gt_sitk.GetSpacing())
    rb.SetSize(gt_sitk.GetSize())
    rb.SetOutputOrigin(gt_sitk.GetOrigin())
    rb.SetOutputDirection(gt_sitk.GetDirection())
    rb.SetInterpolator(sitk.sitkNearestNeighbor)
    rb.SetDefaultPixelValue(0)
    rb.SetTransform(sitk.Transform())
    return rb.Execute(mask_sitk_1mm)


def infer_and_save(pid, img_dir, lbl_dir, models, dev,
                   ps=None, stride_factor=2, force_rerun=False):
    if ps is None: ps = CFG["patch_size"]
    out_path = os.path.join(CFG["pred_dir"], f"{pid}.nii.gz")

    if os.path.exists(out_path) and not force_rerun:
        return True, "skip"

    try:
        # Load imagine
        base    = os.path.join(img_dir, pid)
        def load_ch(path):
            si  = sitk.ReadImage(str(path))
            sr  = _resample_sitk(si, tuple(CFG["target_spacing"]), sitk.sitkLinear)
            arr = sitk.GetArrayFromImage(sr).astype(np.float32)
            while arr.ndim > 3: arr = arr.squeeze(0)
            return _norm_channel(arr, tuple(CFG["clip_percentile"])), sr

        p0, sr0 = load_ch(os.path.join(base, f"{pid}_0000.nii.gz"))
        p1_path = os.path.join(base, f"{pid}_0001.nii.gz")
        p2_path = os.path.join(base, f"{pid}_0002.nii.gz")
        p1, _   = load_ch(p1_path) if os.path.exists(p1_path) else (p0.copy(), None)
        p2, _   = load_ch(p2_path) if os.path.exists(p2_path) else (p1.copy(), None)
        img_arr = np.stack([p0, p1, p2], axis=0)

        C, D, H, W = img_arr.shape
        print(f"    Shape 1mm: D={D} H={H} W={W} | patch={ps}")

        # Sliding window
        prob = sliding_window(img_arr, models, ps, stride_factor,
                              dev, CFG["use_tta"], CFG["tta_flips"])

        # Breast mask + post-processing
        breast_mask = compute_breast_mask(img_arr) if CFG["use_breast_mask"] else None
        mask_1mm    = postprocess(prob, breast_mask)

        prob_max = float(prob.max())
        print(f"    prob_max={prob_max:.3f} | "
              f"mask_vox={mask_1mm.sum()} | thresh={CFG['threshold']}")

        # Resample înapoi în spațiul GT
        mask_sitk_1mm = sitk.GetImageFromArray(mask_1mm)
        mask_sitk_1mm.CopyInformation(sr0)

        gt_sitk     = sitk.ReadImage(os.path.join(lbl_dir, f"{pid}.nii.gz"))
        mask_orig   = resample_back(mask_sitk_1mm, gt_sitk)
        mask_out_arr = sitk.GetArrayFromImage(mask_orig).astype(np.uint8)
        mask_out    = sitk.GetImageFromArray(mask_out_arr)
        mask_out.CopyInformation(gt_sitk)
        sitk.WriteImage(mask_out, out_path)

        # DSC rapid
        gt_arr   = sitk.GetArrayFromImage(gt_sitk) > 0
        pred_arr = mask_out_arr > 0
        inter    = (gt_arr & pred_arr).sum()
        union    = gt_arr.sum() + pred_arr.sum()
        dsc_q    = float(2 * inter / max(union, 1))

        torch.cuda.empty_cache()
        return True, (f"vox_pred={int(pred_arr.sum())} "
                      f"vox_gt={int(gt_arr.sum())} "
                      f"dsc_quick={dsc_q:.3f}")

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if ps > 64:
            print(f"  OOM cu patch={ps}, retry cu patch=64...")
            return infer_and_save(pid, img_dir, lbl_dir, models, dev,
                                  ps=64, stride_factor=stride_factor,
                                  force_rerun=force_rerun)
        return False, "OOM chiar și cu patch=64"
    except Exception as e:
        import traceback
        return False, traceback.format_exc()


# ════════════════════════════════════════════════════════════
#  SANITY CHECK (la fel ca v7 dar cu checkpoint-urile v8)
# ════════════════════════════════════════════════════════════

def run_sanity_check(te_pids, img_dir, lbl_dir, models, dev, n=5):
    print(f"\n{'─'*60}")
    print(f"SANITY CHECK v8 — primii {n} pacienți")
    print(f"Threshold: {CFG['threshold']} | MinSize: {CFG['min_comp_size']} "
          f"| BreastMask: {CFG['use_breast_mask']}")
    print(f"{'─'*60}")

    dscs = []
    for pid in te_pids[:n]:
        try:
            base = os.path.join(img_dir, pid)
            def load_ch(path):
                si  = sitk.ReadImage(str(path))
                sr  = _resample_sitk(si, tuple(CFG["target_spacing"]),
                                      sitk.sitkLinear)
                arr = sitk.GetArrayFromImage(sr).astype(np.float32)
                while arr.ndim > 3: arr = arr.squeeze(0)
                return _norm_channel(arr, tuple(CFG["clip_percentile"])), sr

            p0, sr0 = load_ch(os.path.join(base, f"{pid}_0000.nii.gz"))
            p1_path = os.path.join(base, f"{pid}_0001.nii.gz")
            p2_path = os.path.join(base, f"{pid}_0002.nii.gz")
            p1, _   = load_ch(p1_path) if os.path.exists(p1_path) else (p0.copy(), None)
            p2, _   = load_ch(p2_path) if os.path.exists(p2_path) else (p1.copy(), None)
            img_arr = np.stack([p0, p1, p2], axis=0)

            prob = sliding_window(img_arr, models, CFG["patch_size"], 2,
                                  dev, False, CFG["tta_flips"])
            breast_mask = compute_breast_mask(img_arr) if CFG["use_breast_mask"] else None
            mask_1mm    = postprocess(prob, breast_mask)

            mask_sitk_1mm = sitk.GetImageFromArray(mask_1mm)
            mask_sitk_1mm.CopyInformation(sr0)

            gt_sitk      = sitk.ReadImage(os.path.join(lbl_dir, f"{pid}.nii.gz"))
            mask_orig    = resample_back(mask_sitk_1mm, gt_sitk)
            mask_out_arr = sitk.GetArrayFromImage(mask_orig).astype(np.uint8)

            gt_arr   = sitk.GetArrayFromImage(gt_sitk) > 0
            pred_arr = mask_out_arr > 0
            inter    = (gt_arr & pred_arr).sum()
            union    = gt_arr.sum() + pred_arr.sum()
            dsc_q    = float(2 * inter / max(union, 1))
            dscs.append(dsc_q)

            torch.cuda.empty_cache()
            status = "✓✓" if dsc_q > 0.6 else ("✓" if dsc_q > 0.3 else "✗")
            print(f"  {status} {pid}: DSC={dsc_q:.3f} "
                  f"(pred={int(pred_arr.sum())} gt={int(gt_arr.sum())})")
        except Exception as e:
            print(f"  ✗ {pid}: EROARE {e}")

    if dscs:
        avg = np.mean(dscs)
        print(f"\n  Media DSC pe {n} pacienți: {avg:.3f}")
        if avg > 0.55:
            print(f"  ✓✓ Excelent! Hard negative mining a funcționat.")
        elif avg > 0.35:
            print(f"  ✓ Îmbunătățire față de v6. Rulează inferența completă.")
        else:
            print(f"  ⚠ DSC încă mic. Verifică histogramele din threshold_search.py")
    print(f"{'─'*60}\n")
    return np.mean(dscs) if dscs else 0.0


# ════════════════════════════════════════════════════════════
#  SCORING
# ════════════════════════════════════════════════════════════

def compute_dsc(gt_path, pred_path):
    try:
        gt   = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path))) > 0
        pred = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_path))) > 0
        inter = (gt & pred).sum(); union = gt.sum() + pred.sum()
        return 1.0 if union == 0 else float(2 * inter / union)
    except:
        return np.nan


def compute_hd95(gt_path, pred_path, hd_max=150):
    try:
        gt_img   = sitk.ReadImage(str(gt_path))
        pred_img = sitk.ReadImage(str(pred_path))
        gt_arr   = sitk.GetArrayFromImage(gt_img)   > 0
        pred_arr = sitk.GetArrayFromImage(pred_img) > 0
        if gt_arr.sum() == 0 and pred_arr.sum() == 0: return 1.0
        if gt_arr.sum() == 0 or pred_arr.sum() == 0:  return 0.0
        hf = sitk.HausdorffDistanceImageFilter()
        hf.Execute(sitk.Cast(gt_img, sitk.sitkUInt8),
                   sitk.Cast(pred_img, sitk.sitkUInt8))
        return float(max(0.0, 1.0 - hf.GetAverageHausdorffDistance() / hd_max))
    except:
        return np.nan


def compute_hd95_correct(gt_path, pred_path, hd_max=150):
    """
    Calculează NormHD în spațiul ORIGINAL al imaginii (spacing neuniform).
    Asta e ce face scriptul oficial al competiției.
    """
    try:
        gt_sitk = sitk.ReadImage(str(gt_path))
        pred_sitk = sitk.ReadImage(str(pred_path))

        gt_arr = sitk.GetArrayFromImage(gt_sitk) > 0
        pred_arr = sitk.GetArrayFromImage(pred_sitk) > 0

        # Cazuri triviale
        if gt_arr.sum() == 0 and pred_arr.sum() == 0:
            return 0.0  # ambele goale = distanță 0
        if gt_arr.sum() == 0 or pred_arr.sum() == 0:
            return 1.0  # unul gol = distanță maximă

        # Hausdorff în spațiul original (SimpleITK ține cont de spacing automat)
        hf = sitk.HausdorffDistanceImageFilter()
        hf.Execute(
            sitk.Cast(gt_sitk, sitk.sitkUInt8),
            sitk.Cast(pred_sitk, sitk.sitkUInt8)
        )
        avg_hd = hf.GetAverageHausdorffDistance()

        # Normalizare: mai mic = mai bun (ca în leaderboard)
        norm_hd = min(1.0, avg_hd / hd_max)
        return float(norm_hd)

    except Exception as e:
        print(f"  Eroare HD: {e}")
        return 1.0

def run_scoring(te_pids, lbl_dir, pred_dir, save_dir):
    print(f"\n{'='*60}\nSCORING OFICIAL v8\n{'='*60}")
    results = []
    for idx, pid in enumerate(te_pids):
        pred_path = os.path.join(pred_dir, f"{pid}.nii.gz")
        gt_path   = os.path.join(lbl_dir,  f"{pid}.nii.gz")
        if not os.path.exists(pred_path):
            results.append({"patient_id": pid, "DSC": np.nan, "NormHD": np.nan})
            continue
        dsc    = compute_dsc(gt_path, pred_path)
        normhd = compute_hd95(gt_path, pred_path)
        results.append({"patient_id": pid, "DSC": dsc, "NormHD": normhd})
        if (idx + 1) % 30 == 0:
            valid = [r for r in results if not np.isnan(r.get("DSC", np.nan))]
            avg_d = np.mean([r["DSC"] for r in valid]) if valid else 0
            print(f"  [{idx+1}/{len(te_pids)}] DSC curent: {avg_d:.4f}")

    df       = pd.DataFrame(results)
    df_valid = df.dropna(subset=["DSC", "NormHD"])
    mean_dsc    = df_valid["DSC"].mean()
    mean_normhd = df_valid["NormHD"].mean()
    perf_score  = 0.5 * (mean_dsc + mean_normhd)

    print(f"\n  Pacienți valizi: {len(df_valid)}/{len(te_pids)}")
    print(f"  DSC:    {mean_dsc:.4f} ± {df_valid['DSC'].std():.4f}")
    print(f"  NormHD: {mean_normhd:.4f} ± {df_valid['NormHD'].std():.4f}")
    print(f"  Perf:   {perf_score:.4f}")

    print(f"\n{'─'*60}")
    print(f"  Baseline: 0.687 | FME: 0.713 | ViCOROB: 0.718 | MIC: 0.736")
    print(f"  → Tu (v8, neg_ratio={CFG['neg_patch_ratio']:.0%}): {mean_dsc:.4f}")
    if   mean_dsc > 0.736: print(f"  ★★ PESTE MIC! +{mean_dsc-0.736:.4f}")
    elif mean_dsc > 0.718: print(f"  ★ Între locul 1 și 2!")
    elif mean_dsc > 0.713: print(f"  ★ Între locul 2 și 3!")
    elif mean_dsc > 0.687: print(f"  ✓ Peste baseline!")
    else:                   print(f"  ⚠ Sub baseline — verifică postprocessing")
    print(f"{'─'*60}")

    df.to_csv(os.path.join(save_dir, "results_v8.csv"), index=False)
    summary = {
        "mean_dsc":       float(mean_dsc),
        "std_dsc":        float(df_valid["DSC"].std()),
        "mean_normhd":    float(mean_normhd),
        "performance":    float(perf_score),
        "threshold":      CFG["threshold"],
        "neg_patch_ratio": CFG["neg_patch_ratio"],
        "version":        "v8",
        "n_patients":     int(len(df_valid)),
    }
    with open(os.path.join(save_dir, "scoring_v8.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Salvat: results_v8.csv + scoring_v8.json")
    return summary


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("UNet++ 3D MAMA-MIA v8 — Hard Negative Mining")
    print(f"neg_ratio={CFG['neg_patch_ratio']:.0%} | "
          f"lr={CFG['lr']:.0e} | epochs={CFG['epochs']}")
    print(f"dice_w={CFG['dice_weight']} | focal_w={CFG['focal_weight']} | "
          f"grad_clip={CFG['grad_clip']}")
    print(f"threshold={CFG['threshold']} | min_comp={CFG['min_comp_size']}")
    print("=" * 60)

    pids, lbls, img_dir, lbl_dir, te_pids = collect_patients(CFG)

    # ── ANTRENAMENT ─────────────────────────────────────────
    print(f"\nÎncepem fine-tuning v8 ({CFG['n_folds']} folduri × "
          f"{CFG['epochs']} epoci max)...")
    results_cv = run_cv(pids, lbls, img_dir, lbl_dir, CFG)

    # ── INFERENȚĂ ───────────────────────────────────────────
    ckpt_paths = [r["ckpt"] for r in results_cv]
    models = load_models_for_infer(ckpt_paths, device)

    if not models:
        print("EROARE: Niciun model valid!"); return

    # Sanity check pe primii 5 pacienți test
    avg_dsc = run_sanity_check(te_pids, img_dir, lbl_dir, models, device, n=5)

    if avg_dsc < 0.1:
        print("⛔ Sanity check eșuat — verifică parametrii."); return

    # Inferență completă
    already   = [p for p in te_pids
                 if os.path.exists(os.path.join(CFG["pred_dir"], f"{p}.nii.gz"))]
    remaining = [p for p in te_pids if p not in set(already)]

    print(f"Deja procesați: {len(already)} | De procesat: {len(remaining)}")

    if remaining:
        print(f"\n{'─'*60}\nINFERENȚĂ v8 — {len(remaining)} pacienți\n{'─'*60}")
        errors = []; t0 = time.time()
        for idx, pid in enumerate(remaining):
            print(f"\n[{idx+1}/{len(remaining)}] {pid}")
            t1 = time.time()
            ok, info = infer_and_save(pid, img_dir, lbl_dir, models, device)
            dt = time.time() - t1
            if ok: print(f"  ✓ {dt:.0f}s | {info}")
            else:  print(f"  ✗ {info}"); errors.append((pid, info))
        total_min = (time.time() - t0) / 60
        print(f"\nInferență completă în {total_min:.0f}min | Erori: {len(errors)}")

    # ── SCORING FINAL ────────────────────────────────────────
    run_scoring(te_pids, lbl_dir, CFG["pred_dir"], CFG["save_dir"])

    print(f"\nGata! v8 complet.")
    print(f"Checkpoint-uri: {CFG['save_dir']}")
    print(f"Predicții:      {CFG['pred_dir']}")


if __name__ == "__main__":
    main()
