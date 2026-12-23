# Timings

These helper scripts time MLIP vs. the models in this repository.

To run timings:
```
  git clone git@github.com:anyterial-si/mldefects.git && cd mldefects
  cd timings
  
  # On CPU system
  bash prepare.sh cpu
  bash run.sh cpu
  
  # On GPU system
  bash prepare.sh cpu  
  bash run.sh gpu
```

- Where things go: the environments are built in timings/env/cpu and timings/env/gpu (git-ignored), and the result is written to timings/timings_cpu.json or timings/timings_gpu.json.
- Working directory: both scripts must be started from timings/ and stop with a clear message otherwise. Under Slurm they use the submit directory, so submit the job from timings/.
- Settings: the ARM/GPU overrides (TORCH_SPEC, TORCH_INDEX_URL, USE_SITE_TORCH), THREADS and RELAX_ARGS work as before and are documented in the script headers.
