# GreenAgroNet

Reference implementation accompanying the proposed study **GreenAgroNet: An Energy-Aware Segmentation-Guided Lightweight Deep Learning Framework for Sustainable Plant Disease Classification**.

## Status and research integrity

This is newly authored research code for the methodology in the manuscript, not the original code from a completed experiment. The paper explicitly describes its reported figures as illustrative. No trained weights, actual predictions, verified masks, audited split counts, measured accuracy or hardware measurements are included. Run and validate the experiments before replacing any illustrative figures with empirical findings. The reference GhostNet, SegNet-style attention module, loss weights, hash radius and precision search are explicit implementation choices; verify them against the final protocol. This version uses CPU ONNX Runtime FP32/INT8-Conv mixed precision with downstream lesion-weighted feature distortion for per-group screening. It does not implement layer-local distortion at every intermediate activation, FP16 profiling, physical power telemetry, full segmentation baseline comparisons, peak memory/FLOPs, automatic external image leakage checks, or the inference-segmentation control. Those remain to be implemented or measured before claiming full manuscript reproduction. No synthetic scores are exported as experimental results.

## 1. Install

Use Python 3.10 or 3.11, preferably Google Colab with a GPU for training. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

In Colab, select Runtime > Change runtime type > GPU. Upload the extracted code or clone the published repository, then use `%cd GreenAgroNet` and `!pip install -r requirements.txt`. Persist datasets and runs on Google Drive; Colab runtime storage is temporary. Check PyTorch/CUDA compatibility on your actual environment; record `python -m pip freeze > runs/software_versions.txt` and device details.

## 2. Datasets

- PlantVillage (development): https://github.com/spMohanty/PlantVillage-Dataset/tree/master/raw/color
- Cropped PlantDoc (external): https://github.com/pratikkayal/PlantDoc-Dataset
- AgroVision GrapeLeaf Pathology Dataset (external, DOI given in manuscript): https://doi.org/10.21227/eavd-8g90 — IEEE DataPort access conditions apply; the DOI was not independently verified here.

Use only RGB images in the 12 class folders listed in `greenagronet/data.py` in paper Table 2 order. Download the original sources and review their respective licenses. Do not redistribute the raw files without permission. Example:
```
data/
  PlantVillage/raw/color/Apple___Apple_scab/...
  PlantVillage/raw/color/Grape___healthy/...
  PlantDoc/...
  AgroVision/...
  masks/...
```
Keep all 12 chosen class folders, not only the examples above. PlantVillage's leaf-group metadata should be converted to `path,group_id` CSV relative to raw/color; use the same identifier for images of the same leaf or acquisition series. Do not invent unknown group identifiers. The optional hash audit removes decoded exact duplicates and groups near duplicates; manually review questionable matches, including conflicting classes, before training. The 11,085 image count in the paper is provisional before this audit.

```bash
python -m greenagronet.data --root data/PlantVillage/raw/color --groups data/leaf_groups.csv --out runs/splits.csv
```
If verified leaf groups are unavailable use the command without --groups and disclose this limitation. 70/15/15 is approximate by grouped folds. Keep this manifest fixed across all runs. Review its audit JSON.

Manual segmentation reference masks are necessary: annotate lesions with a binary PNG (0=background/non-lesion; 255=lesion). Verified healthy masks may be all zero. Use independently checked boundaries. For annotated images only, copy rows from runs/splits.csv into data/mask_manifest.csv and append a mask column giving the path relative to data/masks. Never move an image/group to another split; review the mask manifest against the audited source. Example formats under examples/ are fictitious schema samples, not dataset labels or usable records. No masks are provided by this repository.

For external evaluation create one manifest per dataset: path,label,class_name,group_id,split,mapping_verified. Set split to external and mapping_verified to yes only after pathology verification. Numeric labels follow the 12-class order in data.py. Confirm Grape Healthy as a direct match, and exclude Esca Leaf Scorch unless equivalence to Esca (Black Measles) has been independently confirmed. Exclude unmatched categories. For PlantDoc use compatible apple/grape/maize classes only. Review possible duplicates with development data manually or by an independent audited comparison before evaluation. Do not tune on either external dataset.

## 3. Training (repeat seeds 42, 123, 2026)

First train the segmenter, then teacher, then student. Each command saves the best validation checkpoint. Example for seed 42:

```bash
python -m greenagronet.train seg --root data/PlantVillage/raw/color --manifest data/mask_manifest.csv --masks data/masks --out runs/42/seg --seed 42
python -m greenagronet.train teacher --root data/PlantVillage/raw/color --manifest runs/splits.csv --out runs/42/teacher --seed 42
python -m greenagronet.train student --root data/PlantVillage/raw/color --manifest runs/splits.csv --teacher runs/42/teacher/best.pt --segmenter runs/42/seg/best.pt --mode sakd --width .75 --out runs/42/student --seed 42
```

The defaults are RGB 224x224, AdamW 0.001/0.0001, batch 32, 100 epochs, cosine schedule, early stopping 10, temperature 4. Adjust segmentation batch size for available memory and document it. Teacher/segmenter frozen during KD. Student candidates .50, .75, 1.00; choose using validation before test. Four nonnegative SAKD coefficients default to 1 each; --weights supports validation-only tuning. Repeat with independent seeds, fixed split and separate output directories.

For ablation, train students with --mode supervised (no teacher), logit, feature, lesion, context (lesion + context, no confidence), sakd. Compare --raw with adaptive preprocessing; retrain matching teacher and segmenter where required. Train teacher with --no-attention for attention control. Baselines can use `train baseline --arch resnet50` or other installed timm architectures with 12-class output and matching training budget. Do not confuse model aliases with exact published variants; log architecture names and parameter counts. The pipeline currently trains from scratch; document any planned pretrained experiment separately.

## 4. ECAQ precision search (validation only, CPU)

Requires the actual trained student/segmenter. Supply a documented power assumption based on your device; do not fabricate watt values. Replace YOUR_WATTS and YOUR_POWER_SOURCE before executing:

```bash
python -m greenagronet.ecaq --root data/PlantVillage/raw/color --manifest runs/splits.csv --checkpoint runs/42/student/best.pt --segmenter runs/42/seg/best.pt --out runs/42/ecaq --estimated-watts YOUR_WATTS --power-source "YOUR_POWER_SOURCE"
```

Candidate search uses actual QDQ-quantized Conv nodes and measured CPU model-only latency, with 50 warmups and 200 timing iterations, repeated three times. Sensitivity combines validation macro-F1 loss and downstream lesion-weighted feature distortion. Quantization calibration uses only validation images. FP32, all-Conv INT8 and partially quantized groups are compared; unsupported ONNX operators/backends can fail, and actual execution precision must be verified in the deployment backend. The assumed 0.22 J/image budget and 0.002 F1 tolerance are configurable. No configuration is selected if infeasible. Energy is estimated from supplied watts times measured latency, not direct telemetry. For physical energy claims integrate actual synchronized device power over inference, specify boundary, sampling rate and repeats; report end-to-end latency separately. Do not imply that a Colab CPU/GPU measurement establishes edge-device performance. Selection.json locks model choice; do not choose based on test output.

## 5. Final evaluation

Only after configuration lock:
```bash
python -m greenagronet.evaluate --root data/PlantVillage/raw/color --manifest runs/splits.csv --checkpoint runs/42/student/best.pt --out runs/42/test
```
This evaluates the FP32 student. For the selected compressed configuration add `--onnx PATH_FROM_SELECTION_JSON` and separate --out. For independently annotated segmentation test:
```bash
python -m greenagronet.evaluate --root data/PlantVillage/raw/color --manifest data/mask_manifest.csv --checkpoint runs/42/seg/best.pt --masks data/masks --out runs/42/seg_test
```
For external data change --root, --manifest and --out, use --split external and the same locked checkpoint/ONNX file. Predictions remain 12-way (no oracle class masking); macro metrics average over represented reference labels, with AUC only for classes having positive and negative examples. Inspect out-of-overlap prediction counts. Per-image predictions, probabilities, confusion matrix, ROC, classification report, accuracy, macro precision/recall/F1/AUC, MCC and segmentation Dice/Jaccard/pixel accuracy are written from actual predictions. Group bootstrap CIs and paired tests:
```bash
python -m greenagronet.statistics --predictions runs/42/test/predictions.csv --compare PATH_TO_MATCHED_BASELINE_PREDICTIONS
```
Aggregate mean and sample SD over the three seeds; do not use independent examples as independent seeds. Publish the audited manifests, mappings, configurations, anonymized result logs and checkpoints only where licensing and consent permit. Preserve the illustrative label on manuscript tables until real results exist.

## 6. Citation and acknowledgements

Cite the manuscript after publication, and the original dataset/architecture publications:
- Mohanty et al. (2016), DOI 10.3389/fpls.2016.01419.
- Singh et al. (2020), DOI 10.1145/3371158.3371196.
- Pimpalkar and Prasad, AgroVision, DOI 10.21227/eavd-8g90 (as cited in manuscript).
- Han et al. (2020), GhostNet, DOI 10.1109/CVPR42600.2020.00165.
- Badrinarayanan et al. (2017), SegNet, DOI 10.1109/TPAMI.2016.2644615.
- Woo et al. (2018), CBAM, DOI 10.1007/978-3-030-01234-2_1.

This code is a reference draft. Review authorship and permissions, then add a license agreed by the research team before public distribution. A public repository without a license does not grant general reuse rights.
