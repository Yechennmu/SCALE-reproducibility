# SCALE

Reproducibility materials for **SCALE: Structure-aware Causal Adaptive Lossless Encoding for Volumetric Medical Images**.

- [Paper tables](results/final_tables/) contains the English and Chinese CSV exports for Tables I–VI and S-I. Table IV is split into its two panels.
- [Results and verification](results/) contains cohort manifests, per-volume byte counts, timings, SHA-256 records of exact reconstruction, and the measurements behind the paired baselines. The primary evaluation covers 2,013 voxel arrays across seven cohorts. The collaborative evaluation covers 508 cases, including 507 eligible for joint coding.
- [Frozen code](code/frozen/) preserves the original project boundaries and includes encoder and decoder source, training and evaluation scripts, configurations, checkpoints, and Windows native libraries. SCALE is named `masklink-a6` in the archived implementation.
- [Data access and run instructions](REPRODUCE.md) identifies the source datasets, cohort files, and executable entry points.
- [Incomplete MRI sequences](REPRODUCE.md#incomplete-mri-sequences) covers the named-sequence codec and the [14-case BraTS evaluation](results/brats_missing/). All 28 retained volumes decoded exactly. In the ten multi-sequence cases, the rate fell from 1.74213 to 1.73010 bpv.
- [Provenance](provenance.json) identifies the supplied manuscript and the source archive by SHA-256. [MANIFEST.sha256](MANIFEST.sha256) covers the files in this repository.

Published rates are based on stored voxel arrays. The TRABIT main-table rate uses the per-volume embedded-mask accounting in [the matched result](results/prior_verified/trabit_embedded_masks_summary.json). The TRABIT timing results use fixed-support packaging. Table III uses the matched collaborative-cohort rates, including the IXI standalone volumes. The reports identify when a comparison comes from a published study.

```powershell
python scripts/verify_archive.py
python scripts/smoke_codec.py
```

The first command verifies the files and selected manuscript results without accessing the source images. The second runs a synthetic voxel-array round trip using the archived A6 codec and its Windows CUDA dependencies.
