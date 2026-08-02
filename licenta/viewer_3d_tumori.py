import os, sys, glob, re

# Configurare UTF-8 pentru terminal pe Windows pentru a evita UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
from scipy.ndimage import zoom, binary_closing, binary_fill_holes

try:
    import nibabel as nib
except ImportError:
    print("pip install nibabel --break-system-packages"); sys.exit(1)
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.io as pio
except ImportError:
    print("pip install plotly --break-system-packages"); sys.exit(1)

# ── CONFIG ──────────────────────────────────────────────────
DATASET_PATH = r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\data\MAMAMIAdataset"
PRED_DIR     = r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\pred_segmentations_v8"
OUTPUT_DIR   = r"C:\Users\sarbu\PycharmProjects\MAMA-MIA\rezultate_v8\viewer_v4"
TARGET_PIDS  = []   # [] = toți; ex: ["DUKE_028", "DUKE_317"]

# Culori (RGB)
C_GT   = (210, 40,  40)    # Roșu   - Ground Truth
C_PRED = (180, 130,  0)    # Auriu  - Predicție
C_TP   = (0,   180,  90)   # Verde  - TP
C_FN   = (220,  50,  50)   # Roșu   - FN
C_FP   = (40,  110, 240)   # Albastru - FP

BG   = 'white'
BG2  = 'rgb(248,248,252)'
FONT = 'Arial'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── UTILS ───────────────────────────────────────────────────
def load_nii(path):
    return nib.load(str(path)).get_fdata().astype(np.float32)

def norm_img(arr):
    mask = arr > 0
    ref  = arr[mask] if mask.sum() > 100 else arr
    p1, p99 = np.percentile(ref, [1, 99])
    return np.clip((arr - p1) / (p99 - p1 + 1e-8), 0, 1)

def ds_mask(mask, factor):
    if factor >= 1.0:
        return mask.astype(np.uint8)
    return (zoom(mask.astype(np.float32), factor, order=1) > 0.4).astype(np.uint8)

def get_stats(gt, pred):
    gt, pred = gt.astype(bool), pred.astype(bool)
    tp = int((gt & pred).sum())
    fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum())
    dsc  = float(2 * tp / max(2 * tp + fp + fn, 1))
    prec = float(tp / max(tp + fp, 1))
    rec  = float(tp / max(tp + fn, 1))
    return dict(DSC=dsc, Precision=prec, Recall=rec,
                TP=tp, FP=fp, FN=fn,
                GT_vox=int(gt.sum()), Pred_vox=int(pred.sum()))

# ── VOXEL MESH (identic cu live server) ─────────────────────
_FACE_DEFS = [
    (( 0,  0,  1), np.array([[1,0,0],[1,1,0],[1,1,1],[1,0,1]], dtype=np.int8)),
    (( 0,  0, -1), np.array([[0,0,0],[0,0,1],[0,1,1],[0,1,0]], dtype=np.int8)),
    (( 0,  1,  0), np.array([[0,1,0],[0,1,1],[1,1,1],[1,1,0]], dtype=np.int8)),
    (( 0, -1,  0), np.array([[0,0,0],[1,0,0],[1,0,1],[0,0,1]], dtype=np.int8)),
    (( 1,  0,  0), np.array([[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=np.int8)),
    ((-1,  0,  0), np.array([[0,0,0],[0,1,0],[1,1,0],[1,0,0]], dtype=np.int8)),
]

def adaptive_ds_factor(shape, max_vox=80_000):
    total = shape[0] * shape[1] * shape[2]
    if total == 0:
        return 0.5
    return max(min(0.5, (max_vox / total) ** (1/3)), 0.15)

def prep_mask_ds(mask, factor):
    if factor < 1.0:
        ds = (zoom(mask.astype(np.float32), factor, order=1) > 0.4).astype(np.uint8)
    else:
        ds = mask.astype(np.uint8)
    if ds.sum() == 0:
        return ds
    struct = np.ones((3, 3, 3), dtype=bool)
    return binary_fill_holes(
        binary_closing(ds.astype(bool), struct, iterations=2)
    ).astype(np.uint8)

def mask_to_voxel_mesh(mask_ds, color_rgb, name, opacity=1.0, showlegend=False):
    if mask_ds.sum() < 1:
        return None

    padded = np.pad(mask_ds.astype(np.uint8), pad_width=1, constant_values=0)
    pZ, pY, pX = np.where(padded > 0)
    if len(pZ) == 0:
        return None

    all_vx, all_vy, all_vz = [], [], []
    all_ti, all_tj, all_tk = [], [], []
    base = 0

    for (dZ, dY, dX), quad_off in _FACE_DEFS:
        nZ, nY, nX = pZ + dZ, pY + dY, pX + dX
        exposed = padded[nZ, nY, nX] == 0
        eZ, eY, eX = pZ[exposed] - 1, pY[exposed] - 1, pX[exposed] - 1
        n = len(eZ)
        if n == 0:
            continue
        for oX, oY, oZ in quad_off:
            all_vx.append(eX + oX)
            all_vy.append(eY + oY)
            all_vz.append(eZ + oZ)
        idx = np.arange(n, dtype=np.int32)
        v0, v1, v2, v3 = base + idx, base + n + idx, base + 2*n + idx, base + 3*n + idx
        all_ti.append(v0); all_tj.append(v1); all_tk.append(v2)
        all_ti.append(v0); all_tj.append(v2); all_tk.append(v3)
        base += 4 * n

    if not all_vx:
        return None

    r, g, b = color_rgb
    return go.Mesh3d(
        x=np.concatenate(all_vx).tolist(),
        y=np.concatenate(all_vy).tolist(),
        z=np.concatenate(all_vz).tolist(),
        i=np.concatenate(all_ti).tolist(),
        j=np.concatenate(all_tj).tolist(),
        k=np.concatenate(all_tk).tolist(),
        color=f"rgb({r},{g},{b})",
        opacity=opacity,
        name=name,
        flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.1, roughness=0.9),
        lightposition=dict(x=300, y=400, z=500),
        hovertemplate=f"<b>{name}</b><extra></extra>",
        showlegend=showlegend,
    )

def scene_cfg(title_x="X", title_y="Y", title_z="Z"):
    ax_cfg = dict(showgrid=True, showbackground=True,
                  backgroundcolor="rgb(235,238,246)",
                  gridcolor="rgba(120,130,180,0.25)",
                  tickfont=dict(color="#94a3b8", size=8),
                  showspikes=False)
    return dict(
        xaxis=dict(**ax_cfg, title=title_x),
        yaxis=dict(**ax_cfg, title=title_y),
        zaxis=dict(**ax_cfg, title=title_z),
        aspectmode='data',
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
        bgcolor="rgb(242,244,250)"
    )

def discover_pids():
    return [os.path.basename(f).replace(".nii.gz","")
            for f in sorted(glob.glob(os.path.join(PRED_DIR,"*.nii.gz")))]

# ── 3D VIEWER ───────────────────────────────────────────────
def create_3d_viewer(pid, gt_arr, pred_arr, stats, out_path):
    ds = adaptive_ds_factor(gt_arr.shape)

    gt_ds   = prep_mask_ds(gt_arr,   ds)
    pred_ds = prep_mask_ds(pred_arr, ds)
    tp_ds   = (gt_ds.astype(bool) & pred_ds.astype(bool)).astype(np.uint8)
    fp_ds   = (~gt_ds.astype(bool) & pred_ds.astype(bool)).astype(np.uint8)
    fn_ds   = (gt_ds.astype(bool) & ~pred_ds.astype(bool)).astype(np.uint8)

    vgt   = stats["GT_vox"]
    vpred = stats["Pred_vox"]
    vtp   = stats["TP"]
    vfn   = stats["FN"]
    vfp   = stats["FP"]

    m_gt   = mask_to_voxel_mesh(gt_ds,   C_GT,   f"GT Expert ({vgt})",  opacity=0.88, showlegend=True)
    m_pred = mask_to_voxel_mesh(pred_ds, C_PRED, f"Predicție ({vpred})",  opacity=0.88, showlegend=True)
    m_tp   = mask_to_voxel_mesh(tp_ds,   C_TP,   f"TP - corect ({vtp})",         opacity=1.0, showlegend=True)
    m_fn   = mask_to_voxel_mesh(fn_ds,   C_FN,   f"FN - ratat ({vfn})",         opacity=1.0, showlegend=True)
    m_fp   = mask_to_voxel_mesh(fp_ds,   C_FP,   f"FP - greșit ({vfp})",         opacity=1.0, showlegend=True)

    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type":"scene"},{"type":"scene"},{"type":"scene"}]],
        subplot_titles=["GT Expert", "Predicție", "Comparație  TP / FN / FP"],
        horizontal_spacing=0.02,
    )

    empty = go.Scatter3d(x=[0],y=[0],z=[0],mode='markers',
                         marker=dict(size=0.1),showlegend=False)

    fig.add_trace(m_gt   or empty, row=1, col=1)
    fig.add_trace(m_pred or empty, row=1, col=2)
    for m in [m_tp, m_fn, m_fp]:
        fig.add_trace(m or empty, row=1, col=3)

    # Adăugare reprezentare în spațiu (axele X, Y, Z ca în live_demo_server.py)
    sz, sy, sx = gt_ds.shape
    for col_idx in [1, 2, 3]:
        for lbl, col, xe, ye, ze in [
            ("X", "#cc3333", sx, 0,  0 ),
            ("Y", "#229933", 0,  sy, 0 ),
            ("Z", "#2255bb", 0,  0,  sz),
        ]:
            fig.add_trace(go.Scatter3d(
                x=[0, xe], y=[0, ye], z=[0, ze],
                mode="lines+text", line=dict(color=col, width=4),
                text=["", lbl],
                textfont=dict(color=col, size=11, family="Arial"),
                textposition="top center", showlegend=False, hoverinfo="skip"
            ), row=1, col=col_idx)

    fig.update_layout(
        title=dict(
            text=f"<b>{pid}</b>   DSC = {stats['DSC']:.3f}   "
                 f"Precizie = {stats['Precision']:.2f}   "
                 f"Recall = {stats['Recall']:.2f}",
            font=dict(size=13, family=FONT, color="#222"),
            x=0.5,
        ),
        scene=scene_cfg("X", "Y", "Z"),
        scene2=scene_cfg("X", "Y", "Z"),
        scene3=scene_cfg("X", "Y", "Z"),
        paper_bgcolor=BG,
        font=dict(color="#333", family=FONT),
        margin=dict(l=10, r=10, t=70, b=10),
        height=520,
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#e2e8f0", borderwidth=1,
            font=dict(size=11, family=FONT, color="#333"),
        ),
        showlegend=True,
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color="#444", family=FONT)

    pio.write_html(fig, file=out_path, auto_open=False, include_plotlyjs='cdn')
    print(f"    3D: {os.path.basename(out_path)}")

# ── 2D VIEWER ───────────────────────────────────────────────
def create_2d_viewer(pid, gt_arr, pred_arr, img_arr, stats, out_path):
    img_n = norm_img(img_arr)

    pts = np.argwhere(gt_arr > 0)
    if len(pts) == 0:
        pts = np.argwhere(pred_arr > 0)
    if len(pts) > 0:
        cz, cy, cx = int(pts[:,0].mean()), int(pts[:,1].mean()), int(pts[:,2].mean())
    else:
        cz, cy, cx = [s//2 for s in gt_arr.shape]

    tp_arr = (gt_arr.astype(bool) & pred_arr.astype(bool)).astype(np.uint8)
    fp_arr = (~gt_arr.astype(bool) & pred_arr.astype(bool)).astype(np.uint8)
    fn_arr = (gt_arr.astype(bool) & ~pred_arr.astype(bool)).astype(np.uint8)

    planes = [
        ("Axial",   cz, lambda a,s: a[s,:,:]),
        ("Coronal", cy, lambda a,s: a[:,s,:]),
        ("Sagital", cx, lambda a,s: a[:,:,s]),
    ]

    titles = []
    for pn,_,_ in planes:
        for cl in ["MRI", "GT", "Predictie", "TP / FN / FP"]:
            titles.append(f"{pn} — {cl}")

    fig = make_subplots(rows=3, cols=4, subplot_titles=titles,
                        horizontal_spacing=0.03, vertical_spacing=0.07)

    def hm(img_sl):
        return go.Heatmap(z=img_sl, colorscale='gray',
                          showscale=False, zmin=0, zmax=1, showlegend=False)

    def overlay(img_sl, mask_sl, r, g, b, a=0.60):
        out = [hm(img_sl)]
        if mask_sl.sum() > 0:
            cs = [[0,'rgba(0,0,0,0)'],[0.4999,'rgba(0,0,0,0)'],
                  [0.5,f'rgba({r},{g},{b},{a})'],[1,f'rgba({r},{g},{b},{a})']]
            out.append(go.Heatmap(z=mask_sl.astype(float), colorscale=cs,
                                  showscale=False, zmin=0, zmax=1, showlegend=False))
        return out

    def combined(img_sl, tp_sl, fn_sl, fp_sl):
        out = [hm(img_sl)]
        for ms, r, g, b in [(fp_sl,*C_FP),(fn_sl,*C_FN),(tp_sl,*C_TP)]:
            if ms.sum() > 0:
                cs = [[0,'rgba(0,0,0,0)'],[0.4999,'rgba(0,0,0,0)'],
                      [0.5,f'rgba({r},{g},{b},0.65)'],[1,f'rgba({r},{g},{b},0.65)']]
                out.append(go.Heatmap(z=ms.astype(float), colorscale=cs,
                                      showscale=False, zmin=0, zmax=1, showlegend=False))
        return out

    for ri, (pname, idx, sl) in enumerate(planes, 1):
        img_sl  = sl(img_n,   idx)
        gt_sl   = sl(gt_arr,  idx)
        pr_sl   = sl(pred_arr,idx)
        tp_sl   = sl(tp_arr,  idx)
        fp_sl   = sl(fp_arr,  idx)
        fn_sl   = sl(fn_arr,  idx)
        fig.add_trace(hm(img_sl), row=ri, col=1)
        for t in overlay(img_sl, gt_sl,  *C_GT):   fig.add_trace(t, row=ri, col=2)
        for t in overlay(img_sl, pr_sl,  *C_PRED): fig.add_trace(t, row=ri, col=3)
        for t in combined(img_sl, tp_sl, fn_sl, fp_sl): fig.add_trace(t, row=ri, col=4)

    fig.update_layout(
        title=dict(
            text=(f"<b>{pid}</b>   DSC = {stats['DSC']:.3f}   "
                  f"GT: {stats['GT_vox']:,} vox   Pred: {stats['Pred_vox']:,} vox   "
                  f"TP: {stats['TP']:,}   FP: {stats['FP']:,}   FN: {stats['FN']:,}"),
            font=dict(size=12, family=FONT, color="#222"), x=0.5,
        ),
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="#333", family=FONT),
        height=900, margin=dict(l=5,r=5,t=70,b=5),
    )
    for i in range(1, 13):
        r, c = (i-1)//4+1, (i-1)%4+1
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
    for ann in fig.layout.annotations:
        ann.font = dict(size=9.5, color="#555", family=FONT)

    pio.write_html(fig, file=out_path, auto_open=False, include_plotlyjs='cdn')
    print(f"    2D: {os.path.basename(out_path)}")

# ── EXTRAGERE STATISTICI DIN HTML ─────────────────────────────
def extract_stats_from_3d(html_path):
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()
        dsc_m   = re.search(r"DSC\s*=\s*([\d.]+)", content)
        prec_m  = re.search(r"Precizi[eieț]+\s*=\s*([\d.]+)", content)
        rec_m   = re.search(r"Recall\s*=\s*([\d.]+)", content)
        return {
            "dsc":  float(dsc_m.group(1))  if dsc_m  else 0.0,
            "prec": float(prec_m.group(1)) if prec_m else 0.0,
            "rec":  float(rec_m.group(1))  if rec_m  else 0.0,
        }
    except Exception:
        return {"dsc": 0.0, "prec": 0.0, "rec": 0.0}

def extract_stats_from_2d(html_path):
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()
        gt_m   = re.search(r"GT:\s*([\d,]+)\s*vox",   content)
        pred_m = re.search(r"Pred:\s*([\d,]+)\s*vox",  content)
        tp_m   = re.search(r"TP:\s*([\d,]+)",           content)
        fp_m   = re.search(r"FP:\s*([\d,]+)",           content)
        fn_m   = re.search(r"FN:\s*([\d,]+)",           content)
        def to_int(m):
            return int(m.group(1).replace(",", "")) if m else 0
        return {
            "gt_vox":   to_int(gt_m),
            "pred_vox": to_int(pred_m),
            "tp":       to_int(tp_m),
            "fp":       to_int(fp_m),
            "fn":       to_int(fn_m),
        }
    except Exception:
        return {"gt_vox": 0, "pred_vox": 0, "tp": 0, "fp": 0, "fn": 0}

# ── INDEX CONSOLIDAT ─────────────────────────────────────────
def create_index_consolidated(generated_this_run, output_dir):
    files_3d = sorted(glob.glob(os.path.join(output_dir, "*_3d.html")))
    patients_dict = {}

    # 1. Adăugăm pacienții generați în rularea curentă
    for g in generated_this_run:
        pid = g["pid"]
        patients_dict[pid] = {
            "pid":      pid,
            "3d":       os.path.basename(g["3d"]),
            "2d":       os.path.basename(g["2d"]),
            "dsc":      g.get("DSC", g.get("dsc", 0.0)),
            "prec":     g.get("Precision", g.get("prec", 0.0)),
            "rec":      g.get("Recall", g.get("rec", 0.0)),
            "gt_vox":   g.get("GT_vox", g.get("gt_vox", 0)),
            "pred_vox": g.get("Pred_vox", g.get("pred_vox", 0)),
            "tp":       g.get("TP", g.get("tp", 0)),
            "fp":       g.get("FP", g.get("fp", 0)),
            "fn":       g.get("FN", g.get("fn", 0)),
        }

    # 2. Pentru restul fișierelor care sunt deja în director, extragem prin regex
    for f3 in files_3d:
        pid = os.path.basename(f3).replace("_3d.html", "")
        if pid in patients_dict:
            continue
        f2 = os.path.join(output_dir, f"{pid}_2d.html")
        if not os.path.exists(f2):
            continue
        s3 = extract_stats_from_3d(f3)
        s2 = extract_stats_from_2d(f2)
        patients_dict[pid] = {
            "pid":      pid,
            "3d":       os.path.basename(f3),
            "2d":       os.path.basename(f2),
            **s3,
            **s2,
        }

    patients = list(patients_dict.values())
    if not patients:
        print("Niciun pacient găsit pentru generarea indexului.")
        return None

    patients_sorted = sorted(patients, key=lambda x: x["dsc"], reverse=True)
    avg_dsc = sum(p["dsc"] for p in patients_sorted) / len(patients_sorted)
    n_good  = sum(1 for p in patients_sorted if p["dsc"] > 0.7)
    n_med   = sum(1 for p in patients_sorted if 0.3 < p["dsc"] <= 0.7)
    n_bad   = sum(1 for p in patients_sorted if p["dsc"] <= 0.3)

    rows = ""
    for rank, p in enumerate(patients_sorted, 1):
        d = p["dsc"]
        if d > 0.7:
            col = "#1a7a2e"
            badge_cls = "badge-good"
            badge_txt = "Bun"
        elif d > 0.3:
            col = "#b06000"
            badge_cls = "badge-med"
            badge_txt = "Mediu"
        else:
            col = "#b01a1a"
            badge_cls = "badge-bad"
            badge_txt = "Slab"

        gt   = p["gt_vox"]
        tp   = p["tp"]
        fp   = p["fp"]
        fn   = p["fn"]
        denom = max(gt, 1)

        rows += f"""
        <tr>
          <td class="rank">#{rank}</td>
          <td class="pid">{p['pid']}</td>
          <td class="dsc-cell" style="color:{col}"><b>{d:.3f}</b></td>
          <td><span class="badge {badge_cls}">{badge_txt}</span></td>
          <td class="num">{p['prec']:.2f}</td>
          <td class="num">{p['rec']:.2f}</td>
          <td class="num">{gt:,}</td>
          <td class="num">{p['pred_vox']:,}</td>
          <td>
            <div class="bar-row">
              <div class="seg tp"  style="width:{min(tp/denom*100,100):.1f}%" title="TP"></div>
              <div class="seg fp"  style="width:{min(fp/denom*100,100):.1f}%" title="FP"></div>
              <div class="seg fn"  style="width:{min(fn/denom*100,100):.1f}%" title="FN"></div>
            </div>
            <div class="bar-nums">TP {tp:,} &nbsp; FP {fp:,} &nbsp; FN {fn:,}</div>
          </td>
          <td class="links">
            <a class="btn btn-3d" href="{p['3d']}" target="_blank">3D</a>
            <a class="btn btn-2d" href="{p['2d']}" target="_blank">2D</a>
          </td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAMA-MIA — Rezultate segmentare</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: #ffffff;
    color: #1a1a1a;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
    padding: 36px 48px 60px;
  }}

  /* ── HEADER ── */
  .header {{
    border-bottom: 2px solid #1a1a1a;
    padding-bottom: 14px;
    margin-bottom: 24px;
  }}
  .header h1 {{
    font-size: 1.35em;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-bottom: 4px;
  }}
  .header p {{
    color: #666;
    font-size: .82em;
  }}

  /* ── STATS SUMMARY ── */
  .summary {{
    display: flex;
    gap: 28px;
    margin-bottom: 24px;
    flex-wrap: wrap;
  }}
  .stat-box {{
    background: #f7f7f7;
    border: 1px solid #e0e0e0;
    border-radius: 4px;
    padding: 12px 20px;
    min-width: 110px;
  }}
  .stat-box .val {{
    font-size: 1.5em;
    font-weight: 700;
    line-height: 1.1;
  }}
  .stat-box .lbl {{
    color: #888;
    font-size: .75em;
    margin-top: 2px;
  }}

  /* ── LEGEND ── */
  .legend {{
    display: flex;
    gap: 20px;
    margin-bottom: 16px;
    font-size: .76em;
    color: #555;
    flex-wrap: wrap;
  }}
  .dot {{
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 4px;
    vertical-align: middle;
  }}

  /* ── TABLE ── */
  table {{
    width: 100%;
    border-collapse: collapse;
  }}
  thead tr {{
    border-bottom: 2px solid #1a1a1a;
  }}
  thead th {{
    text-align: left;
    padding: 7px 10px;
    font-size: .78em;
    font-weight: 700;
    color: #333;
    white-space: nowrap;
  }}
  tbody tr {{
    border-bottom: 1px solid #ececec;
    transition: background .1s;
  }}
  tbody tr:hover {{
    background: #f9f9f9;
  }}
  td {{
    padding: 7px 10px;
    vertical-align: middle;
  }}

  .rank     {{ color: #bbb; font-size: .78em; width: 32px; }}
  .pid      {{ font-weight: 600; font-size: .85em; white-space: nowrap; }}
  .dsc-cell {{ font-size: .92em; width: 60px; }}
  .num      {{ color: #444; font-size: .82em; text-align: right; }}

  /* ── BADGE ── */
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-size: .70em;
    font-weight: 600;
    letter-spacing: .03em;
  }}
  .badge-good {{ background: #e6f4ea; color: #1a7a2e; }}
  .badge-med  {{ background: #fff3e0; color: #b06000; }}
  .badge-bad  {{ background: #fdecea; color: #b01a1a; }}

  /* ── BAR ── */
  .bar-row {{
    display: flex;
    height: 6px;
    background: #eee;
    border-radius: 3px;
    overflow: hidden;
    width: 180px;
    margin-bottom: 3px;
  }}
  .seg.tp {{ background: #1a7a2e; }}
  .seg.fp {{ background: #1565c0; }}
  .seg.fn {{ background: #b01a1a; }}
  .bar-nums {{
    font-size: .67em;
    color: #aaa;
    white-space: nowrap;
  }}

  /* ── BUTTONS ── */
  .links {{ white-space: nowrap; }}
  .btn {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 3px;
    text-decoration: none;
    font-size: .72em;
    font-weight: 600;
    border: 1px solid;
    margin-left: 4px;
    transition: background .12s;
  }}
  .btn-3d {{ border-color: #1a7a2e; color: #1a7a2e; }}
  .btn-3d:hover {{ background: #e6f4ea; }}
  .btn-2d {{ border-color: #1565c0; color: #1565c0; }}
  .btn-2d:hover {{ background: #e3f2fd; }}
</style>
</head>
<body>

<div class="header">
  <h1>MAMA-MIA — Rezultate segmentare tumori mamare</h1>
  <p>UNet++ 3D &nbsp;|&nbsp; Hard Negative Mining &nbsp;|&nbsp; Threshold = 0.78 &nbsp;|&nbsp; {len(patients_sorted)} pacienți</p>
</div>

<div class="summary">
  <div class="stat-box">
    <div class="val">{avg_dsc:.3f}</div>
    <div class="lbl">DSC mediu</div>
  </div>
  <div class="stat-box">
    <div class="val" style="color:#1a7a2e">{n_good}</div>
    <div class="lbl">DSC &gt; 0.7 (bun)</div>
  </div>
  <div class="stat-box">
    <div class="val" style="color:#b06000">{n_med}</div>
    <div class="lbl">DSC 0.3 – 0.7</div>
  </div>
  <div class="stat-box">
    <div class="val" style="color:#b01a1a">{n_bad}</div>
    <div class="lbl">DSC &lt; 0.3 (slab)</div>
  </div>
  <div class="stat-box">
    <div class="val">{len(patients_sorted)}</div>
    <div class="lbl">Total pacienți</div>
  </div>
</div>

<div class="legend">
  <span><span class="dot" style="background:#1a7a2e"></span>Verde = TP (detectat corect)</span>
  <span><span class="dot" style="background:#b01a1a"></span>Roșu = FN (ratat de model)</span>
  <span><span class="dot" style="background:#1565c0"></span>Albastru = FP (detectat greșit)</span>
</div>

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Pacient</th>
      <th>DSC</th>
      <th>Calificativ</th>
      <th style="text-align:right">Precizie</th>
      <th style="text-align:right">Recall</th>
      <th style="text-align:right">GT (vox)</th>
      <th style="text-align:right">Pred (vox)</th>
      <th>TP / FP / FN</th>
      <th>Vizualizare</th>
    </tr>
  </thead>
  <tbody>
    {rows}
  </tbody>
</table>

</body>
</html>"""

    idx_path = os.path.join(output_dir, "INDEX.html")
    with open(idx_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nIndex generat: {idx_path}")
    print(f"  {len(patients_sorted)} pacienți | DSC mediu: {avg_dsc:.3f}")
    print(f"  Bun (>0.7): {n_good}  |  Mediu: {n_med}  |  Slab (<0.3): {n_bad}")
    return idx_path

# ── MAIN ────────────────────────────────────────────────────
def main():
    # Suport pentru parametrul CLI '--index'
    if len(sys.argv) > 1 and sys.argv[1] == "--index":
        print(f"Reconstruire index din: {OUTPUT_DIR}\n{'='*50}")
        create_index_consolidated([], OUTPUT_DIR)
        sys.exit(0)

    img_dir = os.path.join(DATASET_PATH, "images")
    lbl_dir = os.path.join(DATASET_PATH, "segmentations", "expert")
    pids    = TARGET_PIDS if TARGET_PIDS else discover_pids()
    print(f"Pacienți de procesat: {len(pids)}\n{'='*50}")

    generated, skipped = [], []
    for i, pid in enumerate(pids, 1):
        print(f"[{i:>4}/{len(pids)}] {pid}")
        gt_p   = os.path.join(lbl_dir, f"{pid}.nii.gz")
        pred_p = os.path.join(PRED_DIR, f"{pid}.nii.gz")
        img_p  = os.path.join(img_dir, pid, f"{pid}_0000.nii.gz")

        miss = [n for n,p in [("GT",gt_p),("Pred",pred_p),("MRI",img_p)] if not os.path.exists(p)]
        if miss:
            print(f"  Lipsă: {', '.join(miss)}"); skipped.append(pid); continue

        try:
            gt_arr   = (load_nii(gt_p)   > 0).astype(np.uint8)
            pred_arr = (load_nii(pred_p) > 0).astype(np.uint8)
            img_arr  =  load_nii(img_p)
            if gt_arr.shape != pred_arr.shape:
                f = [g/p for g,p in zip(gt_arr.shape, pred_arr.shape)]
                pred_arr = (zoom(pred_arr.astype(float), f, order=0) > 0.5).astype(np.uint8)

            stats  = get_stats(gt_arr, pred_arr)
            out_3d = os.path.join(OUTPUT_DIR, f"{pid}_3d.html")
            out_2d = os.path.join(OUTPUT_DIR, f"{pid}_2d.html")
            print(f"  DSC={stats['DSC']:.3f}  TP={stats['TP']:,}  FP={stats['FP']:,}  FN={stats['FN']:,}")
            create_3d_viewer(pid, gt_arr, pred_arr, stats, out_3d)
            create_2d_viewer(pid, gt_arr, pred_arr, img_arr, stats, out_2d)
            generated.append({**stats,"pid":pid,"3d":out_3d,"2d":out_2d,
                               "gt_vox":stats["GT_vox"],"pred_vox":stats["Pred_vox"]})
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  Eroare: {e}"); skipped.append(pid)

    if generated or os.path.exists(OUTPUT_DIR):
        create_index_consolidated(generated, OUTPUT_DIR)
        if generated:
            avg = np.mean([g["DSC"] for g in generated])
            print(f"\nGata! {len(generated)} pacienți noi. DSC mediu pe rularea curentă: {avg:.3f}")
    else:
        print("\nNiciun pacient procesat.")

if __name__ == "__main__":
    main()