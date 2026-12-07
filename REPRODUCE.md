# Data access and experiment entry points

Obtain the source images through their original providers. Follow their applicable access and redistribution terms. The repository contains the cohort definitions and aggregate and per-volume evidence. It contains no source images or losslessly recoverable source-image streams.

| Cohort | Provider | Test-set evidence |
|---|---|---|
| BraTS 2021 | [Challenge and access](https://www.synapse.org/Synapse:syn25829067/wiki/610863) · [Benchmark description](https://arxiv.org/abs/2107.02314) | [Frozen split](results/protocols/BraTS_split_frozen_mri.csv) · [Full manifest](results/core/full-manifest.json) |
| IXI | [Brain Development IXI](https://brain-development.org/ixi-dataset/) | [Frozen split](results/protocols/IXI_predeclared_split.json) · [Full manifest](results/core/ixi-full-manifest.json) |
| TRABIT2019 | [Kaggle challenge](https://www.kaggle.com/competitions/trabit2019-imaging-biomarkers/data) | [Stored-array split](code/frozen/2026-11-25/trabit/work/trabit-m2/cache/split.json) · [Embedded-mask measurements](results/prior_verified/trabit_embedded_masks.csv) |
| MSD Task01 BrainTumour | [Medical Segmentation Decathlon](http://medicaldecathlon.com/) · [Task01 archive](https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar) | [266-case test protocol](results/core/msd-test266/protocol.json) · [Matched JPEG XL](results/MSD_JPEG_XL/MSD_JPEG_XL_volumes.csv) |
| CHAOS CT | [CHAOS data record](https://zenodo.org/records/3431873) | [Split](results/CHAOS/split.json) · [Test volumes](results/CHAOS/test-volumes.csv) |
| MosMedData CT-3 | [MosMedData](https://mosmed.ai/datasets/covid19_1110/) · [Dataset paper](https://arxiv.org/abs/2005.06465) | [Frozen CT profile](results/MosMedData/configuration.json) · [Test volumes](results/MosMedData/volumes.csv) |
| MRNet | [Stanford MRNet](https://stanfordmlgroup.github.io/competitions/mrnet/) | [Coronal test protocol](results/MRNet/protocol.json) · [Test volumes](results/MRNet/test-volumes.csv) |

## Windows CUDA environment

The original measurements used Windows with an NVIDIA RTX 5060 Laptop GPU. Install the frozen Python dependencies in a Python 3.10 environment. The native DLLs in the archive are Windows x64 builds. Use the same device for encoding and decoding when reproducing the benchmark. The synthetic check uses a small signed-int16 volume and requires no images.

```powershell
$core = 'code/frozen/2026-11-25/trabit'
python -m pip install -r "$core/outputs/trabit-m2/requirements.txt"
python scripts/smoke_codec.py
python "$core/outputs/masklink-a6/codec_a6.py" --help
```

The single-volume encoder and decoder accept NumPy voxel arrays. For the BraTS profile, for example, run the following with a local little-endian int16 or float32 ZYX array.

```powershell
python "$core/outputs/masklink-a6/codec_a6.py" encode --dataset brats --modality t1 --input input.npy --output encoded.stream --device cuda
python "$core/outputs/masklink-a6/codec_a6.py" decode --input encoded.stream --output restored.npy --device cuda
```

## Full cohort experiments

Run each script from its archived project root with the original project-relative layout. Historic cohort runners also reference absolute paths to prepared input data, external baselines, and prior run evidence. Map those paths to locally acquired datasets and the corresponding archived project folders before repeating the full runs. Record any path adaptations separately from the frozen source and its hashes.

| Experiment | Entrypoint | Evidence |
|---|---|---|
| Independent-volume core | [A6 codec](code/frozen/2026-11-25/trabit/outputs/masklink-a6/codec_a6.py) · [BraTS and TRABIT runner](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_full.py) · [IXI runner](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_ixi_full.py) | [Core results](results/core/) |
| TRABIT embedded-mask accounting | [Matched wrapper](code/manuscript_and_checks/trabit_per_volume.py) | [Embedded-mask verification](results/verification/TRABIT_embedded/) |
| MSD migration | [MSD runner](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_msd_test266.py) · [Matched JPEG XL check](code/manuscript_and_checks/verify_msd_jpegxl.py) | [MSD records](results/core/msd-test266/) |
| SCALE Collaborative | [Full runner](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_ordered_residual.py) · [Correction fitting](code/frozen/2026-11-25/trabit/outputs/masklink-a6/train_ordered_residual.py) | [Full results](results/core/ordered-residual/full/) |
| Fixed-panel ablations | [Component evaluator](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_ablation.py) · [No-mask evaluator](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_no_mask.py) · [Correction-off evaluator](code/frozen/2026-11-25/trabit/outputs/masklink-a6/evaluate_no_mask_control.py) | [Component](results/core/ablation/) · [Factorial](results/core/ordered-residual/no-mask-ablation/correction-off/) |
| CHAOS CT | [CHAOS evaluator](code/frozen/2026-12-04/chaos-zenodo-v1-03-890-8/work/chaos_a6_evaluate.py) | [CHAOS results](results/CHAOS/) |
| MosMedData | [CT evaluator](code/frozen/2026-12-02/codex-threads-01a23633-a8d0-7592-be78/work/a6_ct_tune.py) | [MosMedData results](results/MosMedData/) |
| MRNet | [Coronal evaluator](code/frozen/2026-12-02/yo/work/mrnet_a6_tuning_round2.py) | [MRNet results](results/MRNet/) |

Use [BCM-Net](https://github.com/LiuXiangrui/BCM-Net) and [VTM 15.0](https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM/-/tree/VTM-15.0) from their upstream repositories for the external comparison. The archive includes the measured comparison records and the local TRABIT wrapper. The wrapper expects the historical model weights and executable paths. See [the comparison timing record](results/prior_verified/bcm_trabit_timing.json).
