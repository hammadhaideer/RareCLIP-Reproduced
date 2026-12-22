# RareCLIP-Reproduced: RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection

**Reproduction** of the paper [RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection](https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html) (ICCV 2025, pp. 24478-24487). This is **not** the official implementation. Official code: [hjf02/RareCLIP](https://github.com/hjf02/RareCLIP).

**No authors' code or weights are stored here.** The official repository has no licence file, so its code and weights cannot be redistributed. This repository contains only the reproduction layer (`reproduction/`: launcher, scripts, logs, tables, report). [reproduction/scripts/fetch_upstream.sh](reproduction/scripts/fetch_upstream.sh) downloads the official code at the exact commit used (`a8e6d46ee2612a0edbf48c3b88e9998497e2b422`).

> This repository was previously a workspace for a WinCLIP reproduction; that work remains in the git history before the "Repurpose repository" commit.

## Introduction
RareCLIP is an online zero-shot detector on top of a frozen CLIP ViT-L/14@336px. Images are processed one at a time; a memory bank of prototype patch features, built from the images seen so far, yields a rarity score for every incoming patch (nearest neighbours in the bank), which is combined with text-prompt scores from a small trained linear projection. Weights trained on one industrial dataset are applied to the other without further training.

In this reproduction only the evaluation protocol is re-run: the authors' released projection weights are evaluated, nothing is re-trained. Status: **reproduced.** All 14 headline values of Table 1 (RareCLIP rows, MVTec AD and VisA) are matched within 0.07 points, using the authors' released weights and the authors' evaluation code.

![](figures/results.png)

## Reproduction results (paper vs reproduced)
Paper values: Table 1 of the ICCV 2025 paper, row "RareCLIP" (online). Reproduced: mean ± sample std over seeds 0-4 of the authors' `test.sh` protocol; all values in %.

| Dataset | Metric | Paper (mean ± std, 5 runs) | Reproduced (mean ± std, seeds 0-4) | Diff |
|---|---|---|---|---|
| MVTec AD | I-AUROC | 98.2 ± 0.2 | 98.18 ± 0.26 | -0.02 |
| MVTec AD | I-F1max | 97.6 ± 0.1 | 97.61 ± 0.1 | +0.01 |
| MVTec AD | I-AP | 99.3 ± 0.1 | 99.3 ± 0.1 | -0.00 |
| MVTec AD | P-AUROC | 97.7 ± 0.2 | 97.7 ± 0.24 | +0.00 |
| MVTec AD | P-F1max | 64.1 ± 0.7 | 64.13 ± 0.74 | +0.03 |
| MVTec AD | P-AP | 66.1 ± 1.0 | 66.13 ± 1.13 | +0.03 |
| MVTec AD | PRO | 93.5 ± 0.1 | 93.53 ± 0.16 | +0.03 |
| VisA | I-AUROC | 94.4 ± 0.3 | 94.39 ± 0.34 | -0.01 |
| VisA | I-F1max | 90.8 ± 0.4 | 90.87 ± 0.48 | +0.07 |
| VisA | I-AP | 95.3 ± 0.2 | 95.31 ± 0.18 | +0.01 |
| VisA | P-AUROC | 98.8 ± 0.0 | 98.79 ± 0.02 | -0.01 |
| VisA | P-F1max | 50.9 ± 0.3 | 50.92 ± 0.42 | +0.02 |
| VisA | P-AP | 47.5 ± 0.3 | 47.48 ± 0.37 | -0.02 |
| VisA | PRO | 93.5 ± 0.1 | 93.51 ± 0.17 | +0.01 |


Run records, per-run values and every deviation from the paper's setup are in [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Running RareCLIP (reproduced)

### Environment Installation
Clone this repository and fetch the official code (pinned commit):
```
git clone https://github.com/hammadhaideer/RareCLIP-Reproduced.git
cd RareCLIP-Reproduced
bash reproduction/scripts/fetch_upstream.sh code
```

Install the required packages (the authors pin torch 1.13.1; the versions used here are newer and listed in [reproduction/provenance/pip_freeze.txt](reproduction/provenance/pip_freeze.txt)):
```
pip install -r reproduction/requirements.txt
```

### Prepare pretrained checkpoints
The authors' projection weights (`mvtec_pretrained.pth`, `visa_pretrained.pth`) are in the official repository's `weights/` directory and arrive with the fetch script above; SHA-256 in [reproduction/provenance/checkpoints.sha256](reproduction/provenance/checkpoints.sha256). The OpenAI CLIP `ViT-L-14-336px.pt` goes to `cache/` (SHA-256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`, download link in the official code's `open_clip/pretrained.py`).

### Prepare data

#### MVTec AD
- Download and extract [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

#### VisA
- Download and extract [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv` ([instructions](https://github.com/amazon-science/spot-diff?tab=readme-ov-file#data-preparation))

Then run
```
bash reproduction/scripts/prepare_data.sh /path/MVTec-AD /path/VisA dataset
```

#### Data format
The prepared data format should be as follows (the authors' code reads `../dataset/<name>` relative to `code/`)
```
dataset
├── mvtec
    ├── bottle
    ├── cable
    ├── ...
├── visa
    ├── candle
    ├── capsules
    ├── ...
    ├── split_csv
```

### Run the test script
```
bash test.sh
```
Protocol of the authors' `test.sh`: MVTec AD with the VisA-trained weights and VisA with the MVTec-trained weights, online zero-shot, seeds 0 to 4 (the seed fixes the order of the test stream). A quick check of the installation (MVTec AD, seed 0 only) is `SMOKE=1 bash test.sh`. Afterwards
```
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
aggregate the logs into `reproduction/tables/summary.csv` and `figures/results.png`.

## Common evaluation interface
`eval_protocol.py` runs the frozen official RareCLIP inference code on any folder of query images:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 0 --device cuda:0 --img_size 518
```
RareCLIP is an **online zero-shot** method: `--ref_dir`, `--shots` and `--category` are accepted for a common interface and ignored (no reference image is used, the text prompts are fixed). The score of an image depends on the images seen before it, so the stream order is fixed by `--seed` alone (sorted names, then a seeded shuffle); labels are never used. `--weights {mvtec,visa}` picks the released projection weights (default `mvtec`; use `visa` when you evaluate on MVTec AD). The official code is expected in `./code` (`--code` or `RARECLIP_CODE` to change it); the OpenAI CLIP checkpoint goes to `cache/`.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 518x518, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python tests/smoke_test.py --mvtec dataset/mvtec` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores); the committed log is [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found RareCLIP useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{he2025RareCLIP,
  title={RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection},
  author={He, Jianfang and Cao, Min and Peng, Silong and Xie, Qiong},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={24478-24487},
  year={2025}
}
```

## Acknowledgement
All credit for the method, code and weights goes to the authors of RareCLIP ([hjf02/RareCLIP](https://github.com/hjf02/RareCLIP)). The README structure follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
