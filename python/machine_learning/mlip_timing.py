"""Cost of a prediction with the models of this work compared with a relaxation with a universal
machine-learning interatomic potential (MLIP) of the same defect supercell.

  python mlip_timing.py models                       # time per prediction of the four best models
  python mlip_timing.py relax --calculator mace      # MLIP relaxations of example defects (576-atom supercell)
  python mlip_timing.py relax --calculator chgnet

`relax` is not covered by requirements.txt: it needs ase and the MLIP packages (torch, mace-torch,
chgnet); it was run with torch 2.5.1 (CPU), ase 3.30.0, mace-torch 0.3.17 (MACE-MP-0, "medium") and
chgnet 0.4.2. The supercell is the 6x6x2 supercell of 4H-SiC (576 atoms) used in ADAQ, built from
ideal lattice positions; the atoms are relaxed at fixed cell with the neutral ground-state potential,
which is all a universal MLIP provides (no charge state, spin state or excited state).

Results: results/mlip_timing/{models,relax_<calculator>}.toml (relax_<calculator>_<device>.toml for
other devices than cpu). With --out_dir (before the command) they go to another directory, and

  python mlip_timing.py --out_dir DIR collect --kind cpu --output timings_cpu.json

gathers them in one JSON file together with a description of the machine. The scripts in the
directory timings of the repository use this for runs on dedicated cluster nodes.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import toml

from common import RESULTS_DIR, ensure_dir

OUT_DIR = RESULTS_DIR / "mlip_timing"
DEFECTS = ["host", "Vac_C", "Vac_Si+Vac_C", "Vac_Si+N_C", "Vac_Si+Int_C"]


def versions(*packages):
    """Installed versions of the packages (None where not installed), and of Python."""
    found = {"python": platform.python_version()}
    for package in packages:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    return found


def load_average():
    return " ".join(f"{value:.2f}" for value in os.getloadavg())

# PBE lattice parameters of 4H-SiC (Angstrom)
A, C = 3.0945, 10.1320


def supercell():
    """6x6x2 supercell of 4H-SiC (576 atoms), ideal positions."""
    from ase.spacegroup import crystal
    cell = crystal(["Si", "Si", "C", "C"],
                   basis=[(0, 0, 0), (1 / 3, 2 / 3, 1 / 4), (0, 0, 3 / 16), (1 / 3, 2 / 3, 7 / 16)],
                   spacegroup=186, cellpar=[A, A, C, 90, 90, 120])
    return cell.repeat((6, 6, 2))


def nearest(atoms, index, symbol):
    """Index of the atom of the given element closest to atom `index`."""
    distances = atoms.get_distances(index, range(len(atoms)), mic=True)
    candidates = [i for i in np.argsort(distances) if atoms[i].symbol == symbol and i != index]
    return int(candidates[0])


def defects():
    """Example single and double defects: name -> Atoms."""
    from ase import Atom
    host = supercell()
    center = host.cell.cartesian_positions([0.5, 0.5, 0.5])
    si = int(np.argmin(np.linalg.norm(host.positions - center, axis=1) + 1e3 * (host.numbers != 14)))
    c = nearest(host, si, "C")
    out = {}

    atoms = host.copy()
    del atoms[c]
    out["Vac_C"] = atoms

    atoms = host.copy()
    del atoms[sorted([si, c], reverse=True)]
    out["Vac_Si+Vac_C"] = atoms   # divacancy

    atoms = host.copy()
    atoms[c].symbol = "N"
    del atoms[si]
    out["Vac_Si+N_C"] = atoms     # NV center

    # carbon interstitial in the largest void within 2.5 Angstrom of a silicon vacancy
    atoms = host.copy()
    grid = np.linspace(-2.5, 2.5, 41)
    candidates = host.positions[si] + np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    close = host.positions[np.linalg.norm(host.positions - host.positions[si], axis=1) < 7.0]   # si is at the cell center
    void = candidates[np.argmax(np.linalg.norm(candidates[:, None] - close[None], axis=2).min(axis=1))]
    atoms.append(Atom("C", void))
    del atoms[si]
    out["Vac_Si+Int_C"] = atoms
    return {"host": host, **out}


def calculator(name, device="cpu"):
    if name == "mace":
        from mace.calculators import mace_mp
        return mace_mp(model="medium", default_dtype="float64", device=device)
    if name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(use_device=device)
    raise SystemExit(f"unknown calculator {name}")


def relax(name, threads, fmax, max_steps, device="cpu"):
    import torch
    from ase.optimize import LBFGS
    torch.set_num_threads(threads)
    calc = calculator(name, device)
    output = f"relax_{name}.toml" if device == "cpu" else f"relax_{name}_{device}.toml"
    content = {"calculator": name, "device": device, "threads": threads, "fmax": fmax, "max_steps": max_steps,
               "machine": platform.processor() or platform.machine(), "torch": str(torch.__version__),
               "software": versions("torch", "ase", "mace-torch", "chgnet", "e3nn", "pymatgen", "numpy", "scipy"),
               "load_average_start": load_average()}
    if device.startswith("cuda"):
        content["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
        content["cuda"] = str(torch.version.cuda)
    for label, atoms in defects().items():
        atoms.calc = calc
        atoms.get_potential_energy()   # first call (not timed): model start-up
        trace = []
        optimizer = LBFGS(atoms, logfile=None)

        def record():
            trace.append((time.perf_counter(), time.process_time(), float(np.abs(atoms.get_forces()).max()),
                          float(np.linalg.norm(atoms.get_forces(), axis=1).max())))
        wall0, cpu0 = time.perf_counter(), time.process_time()
        optimizer.attach(record)
        converged = optimizer.run(fmax=fmax, steps=max_steps)
        wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
        steps = len(trace) - 1
        entry = {"atoms": len(atoms), "converged": bool(converged), "steps": steps, "wall_s": wall, "cpu_s": cpu,
                 "wall_s_per_step": wall / max(steps, 1), "energy": float(atoms.get_potential_energy()),
                 "fmax_initial": trace[0][3], "fmax_final": trace[-1][3]}
        for threshold in (0.05, 0.01):
            reached = [i for i, t in enumerate(trace) if t[3] < threshold]
            if reached:
                entry[f"steps_to_fmax_{threshold}"] = reached[0]
                entry[f"cpu_s_to_fmax_{threshold}"] = trace[reached[0]][1] - cpu0
                entry[f"wall_s_to_fmax_{threshold}"] = trace[reached[0]][0] - wall0
        content[label] = entry
        print(f"{name} {label}: {steps} steps, wall {wall:.0f} s, CPU {cpu:.0f} s, fmax {entry['fmax_initial']:.2f} -> {entry['fmax_final']:.3f} eV/A", flush=True)
        with open(ensure_dir(OUT_DIR) / output, "w", encoding="utf-8") as file:
            toml.dump(content, file)


def models(repeats):
    """Time per prediction of the four best models of Table 3 (one thread), from the saved weights."""
    from threadpoolctl import threadpool_limits
    from common import load_datasets
    from cv_models import load_model
    from feature_analysis import BEST
    from input_parameters import FEATURES
    content = {"machine": platform.processor() or platform.machine(), "threads": 1,
               "software": versions("numpy", "scipy", "scikit-learn", "pandas"), "load_average_start": load_average()}
    with threadpool_limits(1):
        for (defect_type, target_variable), (descriptor, model, scaling) in BEST.items():
            data, _ = load_datasets(descriptor, defect_type)
            X = data[FEATURES[descriptor]].to_numpy(dtype=float)[:2000]
            predict = load_model(descriptor, defect_type, target_variable, model, scaling, 1)
            predict(X[:10])
            times = []
            for _ in range(repeats):
                start = time.process_time()
                predict(X)
                times.append((time.process_time() - start) / len(X))
            content[f"{defect_type}_{target_variable}"] = {"descriptor": descriptor, "model": model,
                                                           "cpu_s_per_prediction": float(np.min(times))}
            print(f"{defect_type} {target_variable} ({descriptor}, {model}): {np.min(times):.2e} CPU-s per prediction", flush=True)
    with open(ensure_dir(OUT_DIR) / "models.toml", "w", encoding="utf-8") as file:
        toml.dump(content, file)


def collect(kind, output):
    """One JSON file with the results in OUT_DIR and a description of the machine they were made on."""
    def command(*arguments):
        try:
            return subprocess.run(arguments, capture_output=True, text=True, timeout=60, check=False).stdout.strip()
        except OSError:
            return ""
    cpu = sorted({line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo", encoding="utf-8")
                  if line.lower().startswith(("model name", "cpu part", "cpu implementer"))})
    memory = [line.split()[1] for line in open("/proc/meminfo", encoding="utf-8") if line.startswith("MemTotal")]
    hardware = {"machine": platform.machine(), "cpu": cpu, "lscpu_model": command("sh", "-c", "lscpu | grep -i 'model name'"),
                "logical_cpus": os.cpu_count(), "cpus_available": len(os.sched_getaffinity(0)),
                "memory_GiB": round(int(memory[0]) / 2**20, 1) if memory else None, "load_average_end": load_average(),
                "slurm": {key: value for key, value in os.environ.items() if key in (
                    "SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK", "SLURM_JOB_CPUS_PER_NODE", "SLURM_NTASKS",
                    "SLURM_JOB_PARTITION", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE")}}
    if kind == "gpu":
        hardware["nvidia_smi"] = command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    relax = {path.stem.removeprefix("relax_"): toml.load(path) for path in sorted(OUT_DIR.glob("relax_*.toml"))}
    models_path = OUT_DIR / "models.toml"
    content = {"kind": kind, "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "complete": bool(relax) and all(defect in result for result in relax.values() for defect in DEFECTS)
               and (kind != "cpu" or models_path.exists()),
               "hardware": hardware,
               "code": {"commit": command("git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"),
                        "modified": command("git", "-C", str(Path(__file__).parent), "status", "--porcelain", ".")},
               "models": toml.load(models_path) if models_path.exists() else None, "relax": relax}
    with open(output, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=2)
    print(f"wrote {output} (complete: {content['complete']}; relaxations: {', '.join(relax) or 'none'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", help="directory of the results instead of results/mlip_timing")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("models")
    p.add_argument("--repeats", type=int, default=5)
    p = sub.add_parser("relax")
    p.add_argument("--calculator", choices=["mace", "chgnet"], required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--fmax", type=float, default=0.01, help="force convergence criterion (eV/Angstrom)")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda (results of other devices than cpu go to relax_<calculator>_<device>.toml)")
    p = sub.add_parser("collect")
    p.add_argument("--kind", choices=["cpu", "gpu"], required=True)
    p.add_argument("--output", required=True, help="JSON file to write")
    args = parser.parse_args()
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    if args.command == "models":
        models(args.repeats)
    elif args.command == "collect":
        collect(args.kind, args.output)
    else:
        os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
        relax(args.calculator, args.threads, args.fmax, args.max_steps, args.device)
