# Real Dory2 checkpoint validation

DoryX includes a reproducible integration check against the AI Laboratories
Dory2.0-4B Q4_K_M GGUF. The checkpoint is approximately 2.69 GB and is not
committed to this repository.

Run from the repository root:

```bash
bash scripts/validate-dory2-checkpoint.sh
```

The script downloads the checkpoint only when it is absent, verifies its
published SHA-256 before parsing, builds DoryX, runs CTest, and invokes
`doryx-gguf-inspect --dory2`. A successful run requires metadata validation,
complete required tensor inventory, exact expected tensor shapes, and supported
tensor storage ranges to pass.

Optional arguments override the model and report paths:

```bash
bash scripts/validate-dory2-checkpoint.sh /path/to/model.gguf /tmp/dory2-report.txt
```

The model is distributed under OpenMDW License Agreement 1.1. Review the
upstream model repository's LICENSE and NOTICE before redistribution.
