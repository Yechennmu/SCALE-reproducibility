# Reproducing the MaskLink complete-volume ablations

Run the commands from the TRABIT workspace with its existing CUDA-enabled Python environment.

```powershell
$python = 'D:/chenye/medlossless/.venv-medll/Scripts/python.exe'
$scripts = 'experiments/masklink_final_ablation/scripts'
& $python -B "$scripts/study_inputs.py" --audit
& $python -B "$scripts/probability.py"
& $python -B "$scripts/edge_verification.py"
& $python -B "$scripts/execute_study.py"
& $python -B "$scripts/frozen_anchors.py"
& $python -B "$scripts/deployment.py"
& $python -B "$scripts/summarize_study.py"
& $python -B "$scripts/figures.py"
```

The case selection is immutable within this study. The JSON records under `results/test` are written only after independent decoding and contain the original shape, dtype, physical stream SHA-256 and the complete resource identities. Resume by rerunning the queue with the same manifest and procedure. A completed result is reused when its configuration and stream hash match. Treat the original case data, cohort archives and checkpoints as local dependencies under their applicable data licenses.

The frozen base code and checkpoints live under the workspace's `outputs` hierarchy. BraTS source paths and the IXI archive index are inherited from `outputs/brats-ixi-round3/data.py`. TRABIT source arrays are read from `work/trabit-m2/cache`. The full runtime dependencies are the same Python, NumPy, PyTorch, CUDA, imagecodecs, NiBabel and zstandard stack used in the original evaluation. The controlled probability DLL additionally requires the MSVC x64 build tools and the existing generated `range.c` in `work/trabit-masklink-tuning/build`.

The experimental file layout places the study header, coarse packets, coefficient packet and fine-layer packets in one Brotli stream. Non-template masks and any original dtype reconstruction payload are stored outside this layer. In the BraTS shared-support condition, a case container stores one mask and length-delimited modality payloads. The frozen production streams are audited separately. `frozen_payload_alignment.json` compares actual entropy packets, coefficient tables, coarse packets, and physical byte lengths between the two envelopes.

Level 2 byte counts include serialized neural weights, templates and fitted global tables when used. Level 3 incremental counts include both specialized libraries where needed. These incremental charges describe the existing runtime deployment and exclude general Python/CUDA/runtime overhead. The associated table is a deployment analysis.
