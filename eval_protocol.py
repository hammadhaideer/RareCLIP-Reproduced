"""Common evaluation entry point of the *-Reproduced repositories (RareCLIP, ICCV 2025).

Runs the official, frozen RareCLIP inference code on a folder of query images and writes
  out_dir/scores.csv        filename,image_score       (higher = more anomalous)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; the caller resizes it)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

RareCLIP is an online zero-shot method: --ref_dir and --shots are accepted for interface compatibility and IGNORED
(no reference image is used). --category is also unused (RareCLIP uses fixed text prompts).
Online memory: RareCLIP scores each image against a memory built from the images seen before it, so the result depends on
the order of the stream. The order used here is fixed by --seed only (sorted file names, then a seeded shuffle, the same kind of
seeded shuffle as the authors' loaders); it never uses labels, masks or scores.
No tuning: all hyper-parameters are the authors' defaults from their test.py.

example:
  python eval_protocol.py --query_dir Q --out_dir out --ref_dir R --category screw --shots 1 --seed 0 --device cuda:0
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default=None, help="ignored (zero-shot method)")
ap.add_argument("--query_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", default="", help="unused (fixed text prompts)")
ap.add_argument("--shots", type=int, default=0, help="ignored (zero-shot method)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--img_size", type=int, default=518, help="native size of the method")
ap.add_argument("--code", default=os.environ.get("RARECLIP_CODE", "code"), help="official code (reproduction/scripts/fetch_upstream.sh)")
ap.add_argument("--weights", choices=["mvtec", "visa"], default="mvtec",
                help="which released projection weights to use; pick the one NOT trained on the dataset you evaluate")
a = ap.parse_args()

t0 = time.time()
code = os.path.abspath(a.code)
here = os.path.dirname(os.path.abspath(__file__))
query_dir, out_dir = os.path.abspath(a.query_dir), os.path.abspath(a.out_dir)
os.chdir(code)           # the official code reads relative paths (open_clip configs, ../cache)
sys.path.insert(0, code)
import numpy as np, torch
from PIL import Image

_orig_load = torch.load   # torch>=2 shim, see reproduction/REPRODUCTION.md (deviation 2)
torch.load = lambda *x, **k: _orig_load(*x, **({**k, "map_location": "cpu"} if callable(k.get("map_location")) else k))

from rareclip import RareCLIP  # noqa: E402

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def git(*x):
    try:
        return subprocess.check_output(["git", "-C", code, *x], text=True).strip()
    except Exception:
        return "unknown"

gpu = int(a.device.split(":")[1]) if a.device.startswith("cuda") and ":" in a.device else (0 if a.device == "cuda" else -1)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
weights = os.path.join(code, "weights", f"{a.weights}_pretrained.pth")
args = SimpleNamespace(  # defaults of the authors' test.py
    root_path="./", load_path=weights, model="ViT-L-14-336", pretrained="openai", gpu=gpu, features_list_text=[12, 16, 20, 24],
    features_list_rare=[6, 12, 18, 24], image_size=a.img_size, keep_ftime=3, keep_fratio=0.333, keep_snum=200, keep_inum=1000, topk=3,
    LS_ratio=0.01, Rs=1, Rs_freq=20, max_Rs_num=8, Rs_temp=200, text_temp=20, sigma=4, rare_thd=0.3, sampler="SCS",
    k_shot=0, online=1, direct=0, other="")
model = RareCLIP(args)
device = model.device
model.renew_memory()

exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
names = sorted(f for f in os.listdir(query_dir) if f.lower().endswith(exts))
if not names:
    sys.exit(f"no images in {query_dir}")
random.Random(a.seed).shuffle(names)   # stream order depends on the seed only

os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
rows = []
with torch.no_grad(), torch.cuda.amp.autocast():
    for n in names:
        img = model.preprocess(Image.open(os.path.join(query_dir, n)).convert("RGB")).unsqueeze(0).to(device)
        amap, score = model.process_image_and_update(img, update=True)
        np.save(os.path.join(out_dir, "maps", os.path.splitext(n)[0] + ".npy"), amap.squeeze().float().cpu().numpy().astype(np.float16))
        rows.append((n, float(score.item())))
rows.sort()
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows(rows)
json.dump({
    "method": "RareCLIP (ICCV 2025)", "official_repo": "https://github.com/hjf02/RareCLIP", "official_commit": git("rev-parse", "HEAD"),
    "checkpoints": {os.path.basename(weights): sha256(weights), "ViT-L-14-336px.pt (OpenAI CLIP)": sha256(os.path.join(code, "..", "cache", "ViT-L-14-336px.pt")) if os.path.exists(os.path.join(code, "..", "cache", "ViT-L-14-336px.pt")) else "not found"},
    "img_size": a.img_size, "shots": a.shots, "shots_used": 0, "seed": a.seed, "n_queries": len(rows), "device": a.device,
    "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True, "wall_clock_seconds": round(time.time() - t0, 1)},
    open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(rows)} scores and maps to {out_dir}")
