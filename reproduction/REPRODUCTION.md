# RareCLIP (ICCV 2025) - reproduction report

Independent reproduction. Paper: He, Cao, Peng, Xie, *RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection*, ICCV 2025, pp. 24478-24487 ([proceedings page](https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html)). Official code: [hjf02/RareCLIP](https://github.com/hjf02/RareCLIP), commit `a8e6d46ee2612a0edbf48c3b88e9998497e2b422`, **no licence file** (hence nothing of it is stored here; see `scripts/fetch_upstream.sh`).

## What was run
The authors' `test.sh` protocol (their `test.py`, unmodified): MVTec AD with the VisA-trained projection (`visa_pretrained.pth`) and VisA with the MVTec-trained projection (`mvtec_pretrained.pth`), online zero-shot, five seeds (0-4). The seed fixes the random order of the test stream. Nothing was re-trained; the authors' released weights (SHA-256 in `provenance/checkpoints.sha256`) were evaluated. 10 runs in total; exact commands in `results/commands.tsv`, per-category tables in `results/logs/<dataset>/seed<k>/log.txt`, parsed values in `results/metrics.json`.

## Results (paper Table 1, row RareCLIP; all values in %)
See [tables/summary.csv](tables/summary.csv); the same table is in the README. Every one of the 14 means is within 0.07 points of the paper, and every difference is well inside the paper's own run-to-run std (0.0-1.0) and ours (0.02-1.13). One exception to read carefully: the paper reports VisA P-AUROC std as 0.0 and ours is 0.02, i.e. the same value at the reported precision.

![](../figures/results.png)

## Deviations from the paper's setup (all listed)
1. **Library versions.** torch 2.5.1 / numpy 2.4.4 / pandas 3.0.3 / scikit-image 0.26 instead of the authors' pins (torch 1.13.1, numpy 1.24.1, ...). Full list in `provenance/pip_freeze.txt`.
2. **Checkpoint loading shim** (`run_rareclip.py`, outside the authors' files). `rareclip.py` line 66 passes `map_location=lambda storage, loc: storage.cuda(<torch.device>)`, which raises a `TypeError` in torch 2.5; the launcher replaces a callable `map_location` by `'cpu'`. The values are then copied into the CUDA parameters by `load_state_dict`, so the loaded weights are identical. No other code is changed.
3. **Hardware.** NVIDIA A40 shared with other jobs, not the RTX 3090 of the paper.
4. **Dataset path.** `test.py` builds the data path from `root_path + '../dataset/' + <test>`; the `--test_set_path` argument is not used. The data are therefore linked into `dataset/` next to `code/` (`scripts/prepare_data.sh`).
5. **Not reproduced:** RareCLIP-d (`--direct 1`), the few-shot and full-shot comparison (Table 2), the ablations and the latency claim.
6. Nothing was tuned: no hyper-parameter was changed from the authors' defaults and no test-set information was used to choose settings.

## What I learned
- The paper's numbers are reproducible to within rounding with the released weights; the seed only changes the order of the online stream, which moves category-level results more than dataset means. E.g. MVTec AD `screw` image AUROC ranges 86.21-90.43 over the five seeds while the dataset mean image AUROC varies only 0.26 (std).
- The hardest categories are the same ones the memory-bank scoring struggles with: MVTec AD `screw` (seed 0: image AUROC 88.5, the lowest of the 15) and VisA `macaroni2` (image AUROC 76.6-79.1 across seeds).
- The reported dataset means are means of per-category values already multiplied by 100 and rounded to two decimals by the authors' code (`test.py`), so the tables here carry that rounding.

## Limitations I observed
- **Online order dependence.** Because the memory bank is built from the stream, results depend on the test order (seed), as the category ranges above show. Five seeds is a small sample for a std.
- **Latency not comparable.** The paper reports 59.4 ms per image on an RTX 3090. The logs here show 160-442 ms per image, but on a GPU and CPU shared with other jobs, so this reproduction does not confirm or refute the latency claim.
- **Metric implementation.** `utils.py` computes PRO with a 200-step threshold sweep and computes pixel metrics on masks resized to 256 px (`--resize_mask 256` default), so pixel numbers are not directly comparable with evaluations at full resolution.
- **Unlicensed upstream.** Without a licence, third parties formally have no right to reuse the authors' code; this repository therefore only fetches it.
