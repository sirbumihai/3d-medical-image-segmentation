# ============================================================
#  UNet++ 3D MAMA-MIA v6 — FĂRĂ CACHE, LIVE EFICIENT
#
#  PROBLEMA v4/v5: cache .npy necesită 150-300GB disk
#  SOLUȚIA v6:     ZERO cache — procesare live, dar eficientă:
#
#  STRATEGIA DE MEMORIE:
#  ─ Fiecare volum e citit, procesat și aruncat din RAM imediat
#  ─ Niciodată nu avem mai mult de batch_size volume în RAM
#  ─ SimpleITK + resample rulează per-pacient, per-patch
#  ─ LRU cache mic (32 volume) pentru pacienții cei mai accesați
#    → reduce I/O fără să explodeze RAM-ul
#
#  DE CE E MAI RAPID DECÂT v3 (63 min/epocă)?
#  ─ functools.lru_cache(32): dacă același pacient apare în
#    mai multe patch-uri consecutive, nu re-citim de pe disk
#  ─ num_workers=0 INTENȚIONAT pe Windows (evită pickle errors
#    cu SimpleITK și multiprocessing) — dar cu LRU e suficient
#  ─ patches_per_vol=3 cu shuffle=False per volum → cache hit
#
#  ESTIMARE TIMP: ~15-25 min/epocă (față de 63 în v3)
#  RAM: ~4-6 GB maxim (un volum la un moment dat)
#  DISK: 0 GB extra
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

# ─── CONFIGURAȚIE ───────────────────────────────────────────
CFG = {
    "dataset_path":   r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset",
    "nnunet_ckpts": [
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\nnUNet_pretrained_weights\full_image_dce_mri_tumor_segmentation\full_image_dce_mri_tumor_segmentation\fold_0\checkpoint_final.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\nnUNet_pretrained_weights\full_image_dce_mri_tumor_segmentation\full_image_dce_mri_tumor_segmentation\fold_1\checkpoint_final.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\nnUNet_pretrained_weights\full_image_dce_mri_tumor_segmentation\full_image_dce_mri_tumor_segmentation\fold_2\checkpoint_final.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\nnUNet_pretrained_weights\full_image_dce_mri_tumor_segmentation\full_image_dce_mri_tumor_segmentation\fold_3\checkpoint_final.pth",
        r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset\nnUNet_pretrained_weights\full_image_dce_mri_tumor_segmentation\full_image_dce_mri_tumor_segmentation\fold_4\checkpoint_final.pth",
    ],
    "save_dir":  r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v6",
    "pred_dir":  r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\pred_segmentations_v6",

    # ── Preprocessing ─────────────────────────────────────────
    "target_spacing":  (1.0, 1.0, 1.0),
    "clip_percentile": (0.1, 99.9),
    "in_channels":     3,

    # ── LRU cache: câte volume ținem în RAM simultan ──────────
    # 16 volume × ~100MB/vol = ~1.6GB RAM. Mărește dacă ai RAM.
    # Pune 8 dacă ai sub 8GB RAM liber, 32 dacă ai 16GB+ liber.
    "lru_cache_size":  8,

    # ── Arhitectură ───────────────────────────────────────────
    "use_cbam":       True,
    "use_grad_ckpt":  True,

    # ── Antrenament ───────────────────────────────────────────
    "patch_size":      80,
    # patches_per_vol=3: fiecare volum e citit o dată, 3 patch-uri
    # consecutiv → LRU cache hit garantat pentru patch-urile 2 și 3
    "patches_per_vol": 3,
    "n_folds":         3,
    "epochs":          60,
    "batch_size":      1,
    "grad_accum":      4,
    "lr":              2e-4,
    "weight_decay":    1e-5,
    "patience":        20,
    "freeze_epochs":   5,

    # ── Inferență ─────────────────────────────────────────────
    "use_tta":   True,
    "tta_flips": [[2], [3], [4], [2,3], [2,4], [3,4]],
    "use_lcc":   True,

    "seed": 42,
}

random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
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
#  PREPROCESSING LIVE CU LRU CACHE
#
#  load_patient_cached() este wrappat cu lru_cache(maxsize=N).
#  La N=16: maximum 16 volume în RAM simultan (~1.6GB).
#  Dacă același pacient e cerut din nou (patch 2, 3...) → hit,
#  nu se re-citește de pe disk.
#  Când cache-ul e plin, cel mai vechi volum e aruncat automat.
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


def _load_vol_raw(path):
    si  = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(si).astype(np.float32)
    while arr.ndim > 3:
        arr = arr.squeeze(0)
    return si, arr


def _build_loader(lru_size):
    """
    Construiește load_patient_cached cu LRU cache de dimensiunea cerută.
    Separat de CFG pentru a putea fi re-creat cu dimensiune diferită.
    """
    @functools.lru_cache(maxsize=lru_size)
    def load_patient_cached(pid, img_dir, lbl_dir,
                             target_spacing, clip_pct):
        """
        Încarcă, resamplează și normalizează un pacient.
        Returnat ca tuple imutabil (necesar pentru lru_cache).
        target_spacing și clip_pct trebuie să fie tuple (hashable).
        """
        base    = os.path.join(img_dir, pid)
        p0_path = os.path.join(base, f"{pid}_0000.nii.gz")
        p1_path = os.path.join(base, f"{pid}_0001.nii.gz")
        p2_path = os.path.join(base, f"{pid}_0002.nii.gz")
        lbl_path = os.path.join(lbl_dir, f"{pid}.nii.gz")

        def load_ch(path):
            si, _  = _load_vol_raw(path)
            sr     = _resample_sitk(si, target_spacing, sitk.sitkLinear)
            arr    = sitk.GetArrayFromImage(sr).astype(np.float32)
            while arr.ndim > 3: arr = arr.squeeze(0)
            return _norm_channel(arr, clip_pct)

        p0 = load_ch(p0_path)
        p1 = load_ch(p1_path) if os.path.exists(p1_path) else p0.copy()
        p2 = load_ch(p2_path) if os.path.exists(p2_path) else p1.copy()
        img = np.stack([p0, p1, p2], axis=0)  # [3, D, H, W]

        # Label
        si_lbl = sitk.ReadImage(str(lbl_path))
        # Salvăm metadata originală pentru inferență
        orig_meta = {
            "orig_spacing": list(si_lbl.GetSpacing()),
            "orig_size":    list(si_lbl.GetSize()),
            "orig_origin":  list(si_lbl.GetOrigin()),
            "orig_dir":     list(si_lbl.GetDirection()),
        }
        sr_lbl = _resample_sitk(si_lbl, target_spacing, sitk.sitkNearestNeighbor)
        lbl    = (sitk.GetArrayFromImage(sr_lbl) > 0).astype(np.float32)
        while lbl.ndim > 3: lbl = lbl.squeeze(0)

        # Returnăm ca tuple de bytes (imutabil, cacheable)
        # img și lbl sunt convertite la bytes pentru lru_cache
        return (img, lbl, orig_meta)

    return load_patient_cached


# Instanțiem loader-ul global cu dimensiunea din CFG
_patient_loader = _build_loader(CFG["lru_cache_size"])


def load_patient(pid, img_dir, lbl_dir, cfg):
    """Wrapper convenabil peste loader-ul cu LRU cache."""
    img, lbl, meta = _patient_loader(
        pid, img_dir, lbl_dir,
        tuple(cfg["target_spacing"]),
        tuple(cfg["clip_percentile"]),
    )
    return img, lbl, meta


def clear_patient_cache():
    """Curăță cache-ul între folduri (eliberează RAM)."""
    _patient_loader.cache_clear()
    print("  LRU cache curățat.")


# ════════════════════════════════════════════════════════════
#  DATASET — live cu LRU cache, zero disk extra
# ════════════════════════════════════════════════════════════

class MAMAMIA_DS(Dataset):
    """
    Dataset live cu LRU cache intern.

    Ordinea sample-urilor este aranjată astfel încât patch-urile
    aceluiași pacient sunt CONSECUTIVE → cache hit garantat.

    Exemplu cu ppv=3, pids=[A, B, C]:
      idx 0,1,2 → pacient A (citit o dată, 3 patch-uri)
      idx 3,4,5 → pacient B (citit o dată, 3 patch-uri)
      → 2/3 din accese sunt cache hit!
    """

    def __init__(self, pids, img_dir, lbl_dir, cfg,
                 ps=80, ppv=3, augment=True):
        self.pids    = pids
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.cfg     = cfg
        self.ps      = ps
        self.ppv     = ppv
        self.augment = augment
        print(f"  Dataset: {len(pids)} pacienți × {ppv} = "
              f"{len(pids)*ppv} sample-uri | augment={augment}")

    def __len__(self):
        return len(self.pids) * self.ppv

    def _tumor_crop(self, img, lbl):
        ps = self.ps
        C, D, H, W = img.shape
        h = ps // 2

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
        # IMPORTANT: shuffle=False în DataLoader când folosim acest Dataset
        # astfel patch-urile aceluiași pacient rămân consecutive → cache hit
        pid = self.pids[idx // self.ppv]
        try:
            img, lbl, _ = load_patient(pid, self.img_dir, self.lbl_dir, self.cfg)
        except Exception as e:
            print(f"\n  EROARE la {pid}: {e}")
            img, lbl, _ = load_patient(self.pids[0], self.img_dir, self.lbl_dir, self.cfg)

        ip, lp = self._tumor_crop(img, lbl)
        if self.augment:
            ip, lp = self._augment(ip, lp)

        return torch.FloatTensor(ip), torch.FloatTensor(lp).unsqueeze(0)


def make_loader(ds, batch_size, is_train):
    """
    IMPORTANT: shuffle=False pentru train când folosim LRU cache.
    Dataset-ul e deja randomizat prin ordinea pids (shuffled în run_cv).
    Cu shuffle=True, DataLoader ar amesteca idx → pierde cache locality.
    """
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,       # ← CRITIC pentru cache efficiency
        num_workers=0,       # ← 0 pe Windows cu SimpleITK (evită pickle errors)
        pin_memory=True,
    )


# ════════════════════════════════════════════════════════════
#  CBAM 3D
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
#  ARHITECTURĂ UNet++ + CBAM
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
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm3d) and m.weight is not None:
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def transfer_from_nnunet_ensemble(self, ckpt_paths):
        loaded = []
        for p in ckpt_paths:
            if os.path.exists(p):
                ck = torch.load(p, map_location="cpu", weights_only=False)
                loaded.append(ck["network_weights"])
                print(f"  ✓ {os.path.basename(os.path.dirname(p))}")
            else:
                print(f"  ✗ lipsă: {os.path.basename(os.path.dirname(p))}")
        if not loaded:
            print("  ATENȚIE: niciun checkpoint nnUNet!"); return 0

        avg = {}
        for key in loaded[0]:
            try:    avg[key] = torch.stack([s[key].float() for s in loaded]).mean(0)
            except: avg[key] = loaded[0][key]
        print(f"  Ensemble {len(loaded)} folduri nnUNet")

        mods = {0: self.enc0, 1: self.enc1, 2: self.enc2, 3: self.enc3}
        tot  = 0
        for lv, em in mods.items():
            cvs = [m for m in em.modules() if isinstance(m, nn.Conv3d)]
            nms = [m for m in em.modules() if isinstance(m, nn.InstanceNorm3d)]
            for ci in range(2):
                kw  = f"encoder.stages.{lv}.0.convs.{ci}.conv.weight"
                kb  = f"encoder.stages.{lv}.0.convs.{ci}.conv.bias"
                knw = f"encoder.stages.{lv}.0.convs.{ci}.norm.weight"
                knb = f"encoder.stages.{lv}.0.convs.{ci}.norm.bias"
                if kw not in avg or ci >= len(cvs): continue
                nw  = avg[kw]; uc_ = cvs[ci]; un = nms[ci] if ci < len(nms) else None

                if lv == 0 and ci == 0 and nw.shape[1] == 1:
                    w3 = nw.repeat(1, 3, 1, 1, 1) / 3.0
                    if uc_.weight.shape == w3.shape:
                        uc_.weight.data.copy_(w3); tot += 1
                        if kb in avg and uc_.bias is not None:
                            uc_.bias.data.copy_(avg[kb]); tot += 1
                        if un is not None and knw in avg and hasattr(un, 'weight') and un.weight is not None:
                            if un.weight.shape == avg[knw].shape:
                                un.weight.data.copy_(avg[knw])
                                un.bias.data.copy_(avg[knb]); tot += 1
                elif uc_.weight.shape == nw.shape:
                    uc_.weight.data.copy_(nw); tot += 1
                    if kb in avg and uc_.bias is not None:
                        uc_.bias.data.copy_(avg[kb]); tot += 1
                    if un is not None and knw in avg and hasattr(un, 'weight') and un.weight is not None:
                        if un.weight.shape == avg[knw].shape:
                            un.weight.data.copy_(avg[knw])
                            un.bias.data.copy_(avg[knb]); tot += 1

        print(f"  Transfer: {tot}/24 tensori")
        return tot

    def freeze_encoder(self):
        for e in [self.enc0, self.enc1, self.enc2, self.enc3]:
            for p in e.parameters(): p.requires_grad = False
        print("  Encoder FROZEN")

    def unfreeze_encoder(self):
        for e in [self.enc0, self.enc1, self.enc2, self.enc3]:
            for p in e.parameters(): p.requires_grad = True
        print("  Encoder UNFROZEN")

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
        x00 = self._enc(self.enc0, x); x10 = self._enc(self.enc1, self.pool(x00))
        x20 = self._enc(self.enc2, self.pool(x10)); x30 = self._enc(self.enc3, self.pool(x20))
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
#  LOSS + METRICI
# ════════════════════════════════════════════════════════════

class DiceFocalLoss(nn.Module):
    def __init__(self, dw=0.6, fw=0.4, g=2.0):
        super().__init__(); self.dw=dw; self.fw=fw; self.g=g

    def forward(self, lg, t):
        p  = torch.sigmoid(lg)
        pf = p.view(-1); tf = t.view(-1)
        dice  = 1.0 - (2.0*(pf*tf).sum()+1e-5) / (pf.sum()+tf.sum()+1e-5)
        bce   = F.binary_cross_entropy_with_logits(lg, t, reduction='none')
        focal = ((1 - torch.exp(-bce))**self.g * bce).mean()
        return self.dw*dice + self.fw*focal


def dsc_score(lg, t, s=1e-5):
    pr = (torch.sigmoid(lg) > 0.5).float()
    return ((2*(pr*t).sum()+s) / (pr.sum()+t.sum()+s)).item()


# ════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════

def train_epoch(model, loader, opt, crit, scaler, sched, ga=4):
    model.train(); tl = td = 0.0; opt.zero_grad()
    for i, (imgs, lbls) in enumerate(loader):
        imgs, lbls = imgs.to(device), lbls.to(device)
        with autocast("cuda"):
            outs = model(imgs)
            loss = sum(w*crit(o, lbls)
                       for w, o in zip([0.4, 0.3, 0.2, 0.1], outs)) / ga
        scaler.scale(loss).backward()
        if (i+1) % ga == 0 or i == len(loader)-1:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad()
            sched.step()
        with torch.no_grad(): d = dsc_score(outs[-1], lbls)
        tl += loss.item()*ga; td += d
        if i % 10 == 0:
            print(f"  [{i:3d}/{len(loader)}] loss={loss.item()*ga:.4f} dsc={d:.4f}", end="\r")
    return tl/len(loader), td/len(loader)


@torch.no_grad()
def val_epoch(model, loader, crit):
    model.eval(); tl = td = 0.0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        with autocast("cuda"):
            outs = model(imgs); loss = crit(outs[-1], lbls)
        tl += loss.item(); td += dsc_score(outs[-1], lbls)
    return tl/len(loader), td/len(loader)


# ════════════════════════════════════════════════════════════
#  TTA + LCC
# ════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_tta(model, t, flips):
    model.eval(); t = t.to(device)
    with autocast("cuda"): p = torch.sigmoid(model(t)[-1])
    for axes in flips:
        with autocast("cuda"):
            p = p + torch.sigmoid(torch.flip(model(torch.flip(t, axes))[-1], axes))
    return p / (1 + len(flips))


def lcc(mask):
    if mask.sum() == 0: return mask
    labeled, n = ndimage.label(mask)
    if n <= 1: return mask
    sizes = ndimage.sum(mask, labeled, range(1, n+1))
    return (labeled == np.argmax(sizes)+1).astype(np.float32)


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
#  CROSS-VALIDATION
# ════════════════════════════════════════════════════════════

def run_cv(pids, lbls, img_dir, lbl_dir, cfg=CFG):
    skf     = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    pa, la  = np.array(pids), np.array(lbls)
    results = []

    for fold, (ti, vi) in enumerate(skf.split(pa, la)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold+1}/{cfg['n_folds']} | train={len(ti)} | val={len(vi)}")
        print(f"{'='*60}")

        # Shuffle manual al pids (nu shuffle în DataLoader!)
        tr_pids = pa[ti].tolist(); random.shuffle(tr_pids)
        vl_pids = pa[vi].tolist()

        tr_ds = MAMAMIA_DS(tr_pids, img_dir, lbl_dir, cfg,
                            ps=cfg["patch_size"], ppv=cfg["patches_per_vol"], augment=True)
        vl_ds = MAMAMIA_DS(vl_pids, img_dir, lbl_dir, cfg,
                            ps=cfg["patch_size"], ppv=2, augment=False)

        tr_loader = make_loader(tr_ds, cfg["batch_size"], is_train=True)
        vl_loader = make_loader(vl_ds, cfg["batch_size"], is_train=False)

        model = UNetPP_v6(
            in_ch=cfg["in_channels"],
            use_cbam=cfg["use_cbam"],
            use_gc=cfg["use_grad_ckpt"],
        ).to(device)
        model.transfer_from_nnunet_ensemble(cfg["nnunet_ckpts"])
        model.freeze_encoder()

        enc_ids    = set(id(p) for e in [model.enc0, model.enc1, model.enc2, model.enc3]
                         for p in e.parameters())
        enc_params = [p for p in model.parameters() if     id(p) in enc_ids]
        dec_params = [p for p in model.parameters() if not id(p) in enc_ids]

        opt = torch.optim.AdamW([
            {"params": dec_params, "lr": cfg["lr"]},
            {"params": enc_params, "lr": 0.0},
        ], weight_decay=cfg["weight_decay"])

        steps_per_epoch = max(len(tr_loader) // cfg["grad_accum"], 1)
        total_steps     = cfg["epochs"] * steps_per_epoch

        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=[cfg["lr"], cfg["lr"] * 0.3],
            total_steps=total_steps,
            pct_start=cfg["freeze_epochs"] / cfg["epochs"],
            anneal_strategy='cos',
            div_factor=10,
            final_div_factor=1000,
        )

        crit      = DiceFocalLoss()
        scaler    = GradScaler("cuda")
        ckpt_path = os.path.join(cfg["save_dir"], f"fold{fold+1}_best.pth")
        best      = 0.0; no_imp = 0; enc_unfrozen = False
        hist      = {"tl": [], "vl": [], "td": [], "vd": []}

        for ep in range(cfg["epochs"]):
            if ep == cfg["freeze_epochs"] and not enc_unfrozen:
                model.unfreeze_encoder()
                opt.param_groups[1]["lr"] = cfg["lr"] * 0.3
                enc_unfrozen = True
                print(f"  Ep{ep+1}: Encoder UNFROZEN (lr_enc={cfg['lr']*0.3:.1e})")

            # Re-shuffle pids la fiecare epocă (menținând cache locality)
            random.shuffle(tr_pids)
            tr_ds.pids = tr_pids

            t0 = time.time()
            tl, td = train_epoch(model, tr_loader, opt, crit, scaler, sched, cfg["grad_accum"])
            vl, vd = val_epoch(model, vl_loader, crit)
            dt = time.time() - t0

            hist["tl"].append(tl); hist["vl"].append(vl)
            hist["td"].append(td); hist["vd"].append(vd)

            print(f"\nEp {ep+1:3d} [{dt:.0f}s] | "
                  f"tr={td:.4f} | val={vd:.4f} | "
                  f"lr_dec={opt.param_groups[0]['lr']:.1e} "
                  f"lr_enc={opt.param_groups[1]['lr']:.1e}")

            if vd > best:
                best = vd; no_imp = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "val_dsc":     vd,
                    "fold":        fold + 1,
                    "in_channels": cfg["in_channels"],
                    "patch_size":  cfg["patch_size"],
                    "use_cbam":    cfg["use_cbam"],
                }, ckpt_path)
                print(f"  ★ Best DSC: {vd:.4f}")
            else:
                no_imp += 1
                if no_imp >= cfg["patience"]:
                    print(f"  Early stop la epoca {ep+1}"); break

        results.append({"fold": fold+1, "best_dsc": best, "ckpt": ckpt_path})
        _plot_fold(hist, fold+1, best, cfg)
        print(f"\nFold {fold+1} terminat — Best DSC: {best:.4f}")

        # Curăță cache între folduri pentru a elibera RAM
        clear_patient_cache()
        del model, opt, sched, scaler
        torch.cuda.empty_cache()

    scores = [r["best_dsc"] for r in results]
    print(f"\n{'='*60}\nREZULTATE FINALE")
    print(f"  Baseline nnUNet: 0.687 | FME: 0.713 | ViCOROB: 0.718 | MIC: 0.736")
    for r in results: print(f"  Fold {r['fold']}: {r['best_dsc']:.4f}")
    print(f"  Media: {np.mean(scores):.4f} ± {np.std(scores):.4f}\n{'='*60}")

    with open(os.path.join(cfg["save_dir"], "results_cv.json"), "w") as f:
        json.dump({
            "mean": float(np.mean(scores)), "std": float(np.std(scores)),
            "folds": [{"fold": r["fold"], "dsc": r["best_dsc"]} for r in results],
        }, f, indent=2)

    return results


def _plot_fold(hist, fold, best, cfg):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    eps = range(1, len(hist["tl"])+1)
    a1.plot(eps, hist["tl"], "#378ADD", label="Train")
    a1.plot(eps, hist["vl"], "#D85A30", label="Val")
    a1.axvline(x=cfg["freeze_epochs"], color="gray", ls="--", alpha=0.5, label="Unfreeze")
    a1.legend(); a1.grid(alpha=0.3); a1.set_title("Loss")
    a2.plot(eps, hist["td"], "#378ADD", label="Train")
    a2.plot(eps, hist["vd"], "#D85A30", label="Val")
    a2.axhline(y=best,  color="green",  ls=":", alpha=0.7, label=f"Best={best:.4f}")
    a2.axhline(y=0.673, color="orange", ls=":", alpha=0.5, label="v_prev=0.673")
    a2.axhline(y=0.736, color="red",    ls=":", alpha=0.5, label="MIC=0.736")
    a2.legend(); a2.grid(alpha=0.3); a2.set_title("DSC")
    plt.suptitle(f"Fold {fold} — v6 (live+LRU, 3ch+CBAM)")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg["save_dir"], f"fold{fold}.png"), dpi=150, bbox_inches='tight')
    plt.close()


# ════════════════════════════════════════════════════════════
#  INFERENȚĂ
# ════════════════════════════════════════════════════════════

def infer_patient(pid, img_dir, lbl_dir, ckpt_paths, cfg):
    img, _, meta = load_patient(pid, img_dir, lbl_dir, cfg)
    C, D, H, W   = img.shape
    ps     = cfg["patch_size"]
    stride = ps // 2

    z_st = list(range(0, max(D-ps, 0)+1, stride)) or [0]
    y_st = list(range(0, max(H-ps, 0)+1, stride)) or [0]
    x_st = list(range(0, max(W-ps, 0)+1, stride)) or [0]

    g1      = np.exp(-np.linspace(-1, 1, ps)**2 / 0.5).astype(np.float32)
    gauss3d = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    all_probs = []
    for ckpt_path in ckpt_paths:
        if not os.path.exists(ckpt_path): continue
        model = UNetPP_v6(in_ch=cfg["in_channels"],
                           use_cbam=cfg["use_cbam"], use_gc=False).to(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"]); model.eval()

        fp = np.zeros((D, H, W), np.float32)
        fc = np.zeros((D, H, W), np.float32)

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
                    t = torch.FloatTensor(patch).unsqueeze(0)
                    prob = predict_tta(model, t, cfg["tta_flips"]) if cfg["use_tta"] else \
                           torch.sigmoid(model(t.to(device))[-1])
                    pn = prob.squeeze().cpu().numpy()
                    ad = min(ps, D-z0); ah = min(ps, H-y0); aw = min(ps, W-x0)
                    pn = pn[:ad, :ah, :aw]; gc = gauss3d[:ad, :ah, :aw]
                    fp[z0:z0+ad, y0:y0+ah, x0:x0+aw] += pn * gc
                    fc[z0:z0+ad, y0:y0+ah, x0:x0+aw] += gc

        all_probs.append(fp / np.maximum(fc, 1e-8))
        del model; torch.cuda.empty_cache()

    if not all_probs:
        return np.zeros((D, H, W), np.uint8), meta

    avg  = np.mean(all_probs, axis=0)
    mask = (avg > 0.5).astype(np.float32)
    if cfg["use_lcc"] and mask.sum() > 0:
        mask = lcc(mask)

    ms = sitk.GetImageFromArray(mask); ms.SetSpacing(cfg["target_spacing"])
    rb = sitk.ResampleImageFilter()
    rb.SetOutputSpacing(meta["orig_spacing"])
    rb.SetSize([int(s) for s in meta["orig_size"]])
    rb.SetOutputOrigin(meta["orig_origin"])
    rb.SetOutputDirection(meta["orig_dir"])
    rb.SetInterpolator(sitk.sitkNearestNeighbor); rb.SetDefaultPixelValue(0)
    return (sitk.GetArrayFromImage(rb.Execute(ms)) > 0.5).astype(np.uint8), meta


def run_inference(te_pids, img_dir, lbl_dir, results_cv, cfg):
    ckpt_paths = [r["ckpt"] for r in results_cv]
    print(f"\n{'='*60}\nINFERENȚĂ — {len(te_pids)} pacienți\n{'='*60}")
    for idx, pid in enumerate(te_pids):
        print(f"\n[{idx+1}/{len(te_pids)}] {pid}"); t0 = time.time()
        try:
            mask, meta = infer_patient(pid, img_dir, lbl_dir, ckpt_paths, cfg)
            out  = os.path.join(cfg["pred_dir"], f"{pid}.nii.gz")
            ms   = sitk.GetImageFromArray(mask)
            ms.CopyInformation(sitk.ReadImage(
                os.path.join(img_dir, pid, f"{pid}_0000.nii.gz")))
            sitk.WriteImage(ms, out)
            print(f"  ✓ {time.time()-t0:.1f}s | {int(mask.sum())} voxeli")
        except Exception as e:
            print(f"  ✗ EROARE: {e}")
    clear_patient_cache()


# ════════════════════════════════════════════════════════════
#  SCORING
# ════════════════════════════════════════════════════════════

def _quick_dsc(gt_path, pred_path):
    try:
        gt   = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)) > 0
        pred = sitk.GetArrayFromImage(sitk.ReadImage(pred_path)) > 0
        i    = (gt & pred).sum(); u = gt.sum() + pred.sum()
        return 1.0 if u == 0 else float(2*i/u)
    except: return 0.0


def run_scoring(te_pids, lbl_dir, pred_dir, save_dir):
    print(f"\n{'='*60}\nSCORING\n{'='*60}")
    scores = []; missing = 0
    for pid in te_pids:
        pp = os.path.join(pred_dir, f"{pid}.nii.gz")
        if not os.path.exists(pp): missing += 1; continue
        scores.append(_quick_dsc(os.path.join(lbl_dir, f"{pid}.nii.gz"), pp))
    if not scores: print("  Nicio predicție!"); return {}
    print(f"  DSC: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"  Min/Max: {np.min(scores):.4f} / {np.max(scores):.4f} | Missing: {missing}")
    print(f"\n  MIC: 0.736 | ViCOROB: 0.718 | FME: 0.713 | Baseline: 0.687")
    print(f"  → Tu (v6): {np.mean(scores):.4f}")
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump({"mean": float(np.mean(scores)), "std": float(np.std(scores))}, f, indent=2)


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("UNet++ 3D + CBAM — MAMA-MIA v6")
    print("Strategie memorie: ZERO cache disk, LRU RAM mic")
    print(f"LRU size: {CFG['lru_cache_size']} volume (~"
          f"{CFG['lru_cache_size']*100}MB RAM)")
    print("=" * 60)

    pids, lbls, img_dir, lbl_dir, te_pids = collect_patients(CFG)

    # Verificare arhitectură
    m = UNetPP_v6(in_ch=CFG["in_channels"],
                   use_cbam=CFG["use_cbam"], use_gc=False).to(device)
    n = m.transfer_from_nnunet_ensemble(CFG["nnunet_ckpts"])
    ps = CFG["patch_size"]
    with torch.no_grad():
        out = m(torch.randn(1, CFG["in_channels"], ps, ps, ps).to(device))
    print(f"Arhitectură OK: {out[-1].shape} | "
          f"Params: {sum(p.numel() for p in m.parameters())/1e6:.1f}M")
    del m; torch.cuda.empty_cache()

    # Antrenament
    results_cv = run_cv(pids, lbls, img_dir, lbl_dir, CFG)

    # Inferență + scoring
    run_inference(te_pids, img_dir, lbl_dir, results_cv, CFG)
    run_scoring(te_pids, lbl_dir, CFG["pred_dir"], CFG["save_dir"])

    print(f"\nGata! Rezultate: {CFG['save_dir']}")
    print(f"Predicții: {CFG['pred_dir']}")


if __name__ == "__main__":
    main()