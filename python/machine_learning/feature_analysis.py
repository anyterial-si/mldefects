"""Contribution of the descriptor components to the predictions (Supplementary Material, feature analysis).

All analyses use the 10-fold cross-validation of the paper (the single defects are always in the
training set, the MAE is that of the double defects in the test fold) and write one TOML per
case to results/feature_analysis/.

  ablation-kernel   kernel ridge (unscaled, as the best kernel ridge models of Table 3) retrained with
                    one component of the Atomic Descriptor removed; alpha and gamma re-optimized
  ablation-neural   the Table 3 MLP configuration retrained with one component removed
  permutation       permutation importance of each component for the four best models of Table 3,
                    from their saved weights
  elements          kernel ridge with elemental properties in place of the atomic number
  elements-neural   the Table 3 MLP configuration with elemental properties in place of the atomic number
  tables            LaTeX tables from the TOML files -> results/tables/

Components of the descriptors: "species" (the atomic number representation of the point defects; in the
Wyckoff descriptors this block also holds the site category), "distance", "charge" and "spin".

  python feature_analysis.py ablation-kernel --defect_type vacancy-substitutional --jobs 14
  python feature_analysis.py ablation-kernel --defect_type interstitial --grid local
  python feature_analysis.py permutation
  python feature_analysis.py ablation-neural --defect_type vacancy-substitutional --target_variable FE --jobs 14
  python feature_analysis.py elements --defect_type vacancy-substitutional --jobs 14
  python feature_analysis.py tables
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.linalg
import toml
from sklearn.metrics.pairwise import euclidean_distances

from common import (DEFECT_TYPES, KERNEL_GAMMAS, N_SPLITS, RESULTS_DIR, TABLES_DIR, TARGET_VARIABLES, ensure_dir,
                    load_datasets, target_folder)
from cv_models import frames, hyperparameters, mae, predict, split, weights_path
from input_parameters import FEATURES

OUT_DIR = RESULTS_DIR / "feature_analysis"
KERNEL_ALPHAS = [10.0**e for e in range(-8, 3)]

# The four best models of Table 3: (defect type, target) -> (descriptor, model, scaling)
BEST = {("vacancy-substitutional", "FE"): ("sic_no_wyckoff", "neural", "standard"),
        ("vacancy-substitutional", "ZPL"): ("sic_no_wyckoff", "kernel", "unscaled"),
        ("interstitial", "FE"): ("sic_wyckoff", "neural", "standard"),
        ("interstitial", "ZPL"): ("sic_no_wyckoff", "kernel", "unscaled")}

# Interstitial kernel ridge ablation (27 600 training points per fit). For the full descriptor, the
# scores of the Table 3 model are used (Atomic Descriptor, unscaled; FE: gamma 1/5, alpha 1e-2; ZPL:
# gamma 10, alpha 1; kernel_cv_large reproduces its per-fold MAEs in cv_scores.toml). With a component
# removed, alpha and gamma are re-optimized on the grid points adjacent to these optima (LOCAL_GRID):
# the best pair for each target is selected on the folds SELECTION_FOLDS and then evaluated on all ten.
LOCAL_GRID = {0.1: [1e-3, 1e-2, 1e-1], 0.2: [1e-3, 1e-2, 1e-1], 1.0: [1e-3, 1e-2, 1e-1, 1.0, 10.0],
              10.0: [1e-1, 1.0, 10.0], 100.0: [1e-1, 1.0, 10.0]}
SELECTION_FOLDS = [1, 2]

COMPONENTS = ["species", "distance", "charge", "spin"]

# Z: (symbol, period, group, valence electrons, Pauling electronegativity, covalent radius (pm, Cordero
# et al. 2008), first ionization energy (eV, NIST)); values from the mendeleev package (v1.1).
ELEMENTS = {
    1: ('H', 1, 1, 1, 2.2, 31.0, 13.5984), 3: ('Li', 2, 1, 1, 0.98, 128.0, 5.3917),
    4: ('Be', 2, 2, 2, 1.57, 96.0, 9.3227), 5: ('B', 2, 13, 3, 2.04, 84.0, 8.298),
    6: ('C', 2, 14, 4, 2.55, 73.0, 11.2603), 7: ('N', 2, 15, 5, 3.04, 71.0, 14.5341),
    8: ('O', 2, 16, 6, 3.44, 66.0, 13.6181), 9: ('F', 2, 17, 7, 3.98, 57.0, 17.4228),
    11: ('Na', 3, 1, 1, 0.93, 166.0, 5.1391), 12: ('Mg', 3, 2, 2, 1.31, 141.0, 7.6462),
    13: ('Al', 3, 13, 3, 1.61, 121.0, 5.9858), 14: ('Si', 3, 14, 4, 1.9, 111.0, 8.1517),
    15: ('P', 3, 15, 5, 2.19, 107.0, 10.4867), 16: ('S', 3, 16, 6, 2.58, 105.0, 10.36),
    17: ('Cl', 3, 17, 7, 3.16, 102.0, 12.9676), 19: ('K', 4, 1, 1, 0.82, 203.0, 4.3407),
    20: ('Ca', 4, 2, 2, 1.0, 176.0, 6.1132), 31: ('Ga', 4, 13, 3, 1.81, 122.0, 5.9993),
    32: ('Ge', 4, 14, 4, 2.01, 120.0, 7.8994), 33: ('As', 4, 15, 5, 2.18, 119.0, 9.7886),
    34: ('Se', 4, 16, 6, 2.55, 120.0, 9.7524), 35: ('Br', 4, 17, 7, 2.96, 120.0, 11.8138),
    37: ('Rb', 5, 1, 1, 0.82, 220.0, 4.1771), 38: ('Sr', 5, 2, 2, 0.95, 195.0, 5.6949),
    49: ('In', 5, 13, 3, 1.78, 142.0, 5.7864), 50: ('Sn', 5, 14, 4, 1.96, 139.0, 7.3439),
    51: ('Sb', 5, 15, 5, 2.05, 139.0, 8.6084), 52: ('Te', 5, 16, 6, 2.1, 138.0, 9.0098),
    53: ('I', 5, 17, 7, 2.66, 139.0, 10.4512), 54: ('Xe', 5, 18, 8, 2.6, 140.0, 12.1298),
    55: ('Cs', 6, 1, 1, 0.79, 244.0, 3.8939), 56: ('Ba', 6, 2, 2, 0.89, 215.0, 5.2117),
    81: ('Tl', 6, 13, 3, 1.8, 145.0, 6.1083), 82: ('Pb', 6, 14, 4, 1.8, 146.0, 7.4167),
    83: ('Bi', 6, 15, 5, 1.9, 148.0, 7.2855),
}
# Element representations: columns of ELEMENTS (after the symbol) that replace the atomic number of a slot.
# Every representation also has a vacancy indicator per slot, which replaces the sign convention of the
# atomic number representation; an empty slot is all zeros.
ELEMENT_REPRESENTATIONS = {
    "period_group": ["period", "group"],
    "properties": ["valence", "electronegativity", "covalent_radius", "ionization_energy"],
    "period_group_properties": ["period", "group", "valence", "electronegativity", "covalent_radius", "ionization_energy"],
}
ELEMENT_COLUMNS = ["period", "group", "valence", "electronegativity", "covalent_radius", "ionization_energy"]


def component_columns(descriptor):
    """Descriptor columns of each component."""
    features = FEATURES[descriptor]
    return {"species": [f for f in features if f not in ("distance", "charge", "spin")],
            "distance": ["distance"], "charge": ["charge"], "spin": ["spin"]}


def element_features(data, representation):
    """Input parameters with the two atomic-number slots of the Atomic Descriptor replaced by elemental
    properties. representation "atomic_number" returns the Atomic Descriptor itself."""
    if representation == "atomic_number":
        return data[FEATURES["sic_no_wyckoff"]].to_numpy(dtype=float)
    columns = [ELEMENT_COLUMNS.index(c) for c in ELEMENT_REPRESENTATIONS[representation]]
    blocks = []
    for slot in ("vac_sub_defect", "vac_sub_defect_2"):
        a = data[slot].to_numpy()
        block = np.zeros((len(a), 1 + len(columns)))
        block[:, 0] = a < 0   # vacancy: properties of the removed atom, and the indicator
        for i, value in enumerate(a):
            if value != 0:
                properties = ELEMENTS[abs(int(value))][1:]
                block[i, 1:] = [properties[c] for c in columns]
        blocks.append(block)
    return np.hstack(blocks + [data[["distance", "charge", "spin"]].to_numpy(dtype=float)])


# ---------------------------------------------------------------------------------------------------
# Kernel ridge cross-validation (same model as sklearn's KernelRidge(kernel="rbf") in optim_kernel.py,
# but all alphas and both targets are solved from one kernel matrix)

def _scalers(scaling, train):
    """(shift, scale) so that scaled = (x - shift) / scale, as StandardScaler / MinMaxScaler do."""
    if scaling == "unscaled":
        return np.zeros(train.shape[1]), np.ones(train.shape[1])
    if scaling == "standard":
        shift, scale = train.mean(axis=0), train.std(axis=0)
    else:
        shift, scale = train.min(axis=0), train.max(axis=0) - train.min(axis=0)
    return shift, np.where(scale == 0, 1.0, scale)


def _fold_arrays(X, Xs, Y, Ys, fold, scaling):
    train_index, test_index = split(X, fold)
    X_train, Y_train = np.vstack([X[train_index], Xs]), np.vstack([Y[train_index], Ys])
    X_test, Y_test = X[test_index], Y[test_index]
    x_shift, x_scale = _scalers(scaling, X_train)
    y_shift, y_scale = _scalers(scaling, Y_train)
    return ((X_train - x_shift) / x_scale, (Y_train - y_shift) / y_scale, (X_test - x_shift) / x_scale, Y_test,
            y_shift, y_scale)


def _solve(K, Y):
    """Dual coefficients as in sklearn's KernelRidge; K (with alpha on the diagonal) is overwritten."""
    try:
        return scipy.linalg.solve(K, Y, assume_a="pos", overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError:   # numerically singular (identical inputs and a very small alpha)
        return None


def kernel_cv_task(X, Xs, Y, Ys, fold, gamma, alphas, scaling):
    """Test MAEs [alpha, target] of one fold and gamma."""
    import warnings
    warnings.filterwarnings("ignore", category=scipy.linalg.LinAlgWarning)
    X_train, Y_train, X_test, Y_test, y_shift, y_scale = _fold_arrays(X, Xs, Y, Ys, fold, scaling)
    K = np.exp(-gamma * euclidean_distances(X_train, squared=True))
    K_test = np.exp(-gamma * euclidean_distances(X_test, X_train, squared=True))
    n = len(K)
    out = np.full((len(alphas), Y.shape[1]), np.nan)
    for i, alpha in enumerate(alphas):
        A = K.copy()
        A.flat[::n + 1] += alpha
        coef = _solve(A, Y_train)
        if coef is not None:
            out[i] = np.abs(K_test @ coef * y_scale + y_shift - Y_test).mean(axis=0)
    return out


def kernel_cv(X, Xs, Y, Ys, scaling="unscaled", gammas=KERNEL_GAMMAS, alphas=KERNEL_ALPHAS, jobs=1):
    """10-fold mean test MAE [gamma, alpha, target] over the full (gamma, alpha) grid."""
    from joblib import Parallel, delayed
    tasks = [(fold, gamma) for gamma in gammas for fold in range(1, N_SPLITS + 1)]
    results = Parallel(n_jobs=jobs)(delayed(kernel_cv_task)(X, Xs, Y, Ys, fold, gamma, alphas, scaling)
                                    for fold, gamma in tasks)
    scores = np.array(results).reshape(len(gammas), N_SPLITS, len(alphas), Y.shape[1])
    return scores.mean(axis=1)   # nan if any fold failed


def _exp_inplace(D2, gamma, out, threads):
    """out = exp(-gamma * D2), in row blocks on several threads."""
    def block(rows):
        np.multiply(D2[rows], -gamma, out=out[rows])
        np.exp(out[rows], out=out[rows])
    step = max(1, len(D2) // (4 * threads))
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, [slice(i, i + step) for i in range(0, len(D2), step)]))


def kernel_cv_large(X, Xs, Y, Ys, grid, folds, threads, done, log=print):
    """As kernel_cv_task for the folds and the dict gamma -> alphas given, one fit at a time (two n x n
    matrices in memory). done: {"gamma_alpha": {fold: test MAEs [target]}}, updated in place; yields
    after every fold."""
    for fold in folds:
        todo = {gamma: [a for a in alphas if str(fold) not in done.get(f"{gamma}_{a}", {})] for gamma, alphas in grid.items()}
        if not any(todo.values()):
            continue
        X_train, Y_train, X_test, Y_test, _, _ = _fold_arrays(X, Xs, Y, Ys, fold, "unscaled")
        n = len(X_train)
        D2 = euclidean_distances(X_train, squared=True)
        D2_test = euclidean_distances(X_test, X_train, squared=True)
        work = np.empty((n, n), order="F")
        for gamma, alphas in todo.items():
            K_test = np.exp(-gamma * D2_test)
            for alpha in alphas:
                start = time.time()
                _exp_inplace(D2, gamma, work, threads)   # D2 is symmetric, so the memory order does not matter
                work.flat[::n + 1] += alpha
                factor = scipy.linalg.cho_factor(work, lower=True, overwrite_a=True, check_finite=False)
                coef = scipy.linalg.cho_solve(factor, Y_train, check_finite=False)
                maes = np.abs(K_test @ coef - Y_test).mean(axis=0)
                done.setdefault(f"{gamma}_{alpha}", {})[str(fold)] = maes.tolist()
                log(f"fold {fold} gamma {gamma:g} alpha {alpha:g}: MAE {np.round(maes, 4).tolist()} ({time.time() - start:.0f} s)")
        del D2, work
        yield


def _fold_mean(done, key, target, folds):
    return float(np.mean([done[key][str(f)][TARGET_VARIABLES.index(target)] for f in folds]))


def _targets(data, data_single):
    return data[TARGET_VARIABLES].to_numpy(), data_single[TARGET_VARIABLES].to_numpy()


def constant_baseline(Y, Ys):
    """10-fold test MAE [target] of predicting the mean of the training targets."""
    maes = []
    for fold in range(1, N_SPLITS + 1):
        train_index, test_index = split(Y, fold)
        mean = np.vstack([Y[train_index], Ys]).mean(axis=0)
        maes.append(np.abs(Y[test_index] - mean).mean(axis=0))
    return np.mean(maes, axis=0)


def _best(scores, gammas, alphas):
    """Best (MAE, gamma, alpha) per target from scores [gamma, alpha, target]."""
    out = {}
    for t, target in enumerate(TARGET_VARIABLES):
        g, a = np.unravel_index(np.nanargmin(scores[:, :, t]), scores.shape[:2])
        out[target] = {"mae": float(scores[g, a, t]), "gamma": float(gammas[g]), "alpha": float(alphas[a])}
    return out


def _write(name, content):
    path = ensure_dir(OUT_DIR) / f"{name}.toml"
    with open(path, "w", encoding="utf-8") as file:
        toml.dump(content, file)
    print(f"wrote {path.relative_to(RESULTS_DIR)}", flush=True)


def ablation_kernel(defect_type, grid, jobs):
    """Kernel ridge, Atomic Descriptor, unscaled: full descriptor and each component removed."""
    descriptor = "sic_no_wyckoff"
    data, data_single = load_datasets(descriptor, defect_type)
    Y, Ys = _targets(data, data_single)
    columns = component_columns(descriptor)
    name = f"ablation_kernel_{defect_type}"
    path = OUT_DIR / f"{name}.toml"
    content = toml.load(path) if path.exists() else {}
    content.update({"descriptor": descriptor, "defect_type": defect_type, "scaling": "unscaled", "grid": grid,
                    "constant": dict(zip(TARGET_VARIABLES, constant_baseline(Y, Ys).tolist()))})
    variants = [("full", [])] + [(f"without_{c}", [c]) for c in COMPONENTS]
    for variant, dropped in variants:
        features = [f for f in FEATURES[descriptor] if not any(f in columns[c] for c in dropped)]
        X, Xs = data[features].to_numpy(dtype=float), data_single[features].to_numpy(dtype=float)
        if grid == "full":
            scores = kernel_cv(X, Xs, Y, Ys, jobs=jobs)
            content[variant] = dict(_best(scores, KERNEL_GAMMAS, KERNEL_ALPHAS), features=features,
                                    scores={t: scores[:, :, i].tolist() for i, t in enumerate(TARGET_VARIABLES)},
                                    gammas=KERNEL_GAMMAS, alphas=KERNEL_ALPHAS)
        else:
            entry = content.setdefault(variant, {})
            entry["features"] = features
            done = entry.setdefault("fold_scores", {})
            all_folds = list(range(1, N_SPLITS + 1))

            def run(fit_grid, folds):
                for _ in kernel_cv_large(X, Xs, Y, Ys, fit_grid, folds, jobs, done, log=lambda s: print(f"{variant}: {s}", flush=True)):
                    _write(name, content)   # checkpoint after every fold

            if variant == "full":   # the Table 3 model
                for target in TARGET_VARIABLES:
                    scores = toml.load(target_folder(descriptor, defect_type, target) / "cv_scores.toml")["kernel_unscaled"]
                    entry[target] = {"mae": scores["mean_test"], "gamma": scores["hyperparameters"]["gamma"],
                                     "alpha": scores["hyperparameters"]["alpha"]}
                selected = {}
            else:
                run(LOCAL_GRID, SELECTION_FOLDS)
                keys = [(g, a) for g, alphas in LOCAL_GRID.items() for a in alphas]
                selected = {target: min(keys, key=lambda k: _fold_mean(done, f"{k[0]}_{k[1]}", target, SELECTION_FOLDS))
                            for target in TARGET_VARIABLES}
                selected_grid = {}
                for gamma, alpha in set(selected.values()):
                    selected_grid.setdefault(gamma, []).append(alpha)
                run(selected_grid, all_folds)
            for target, (gamma, alpha) in selected.items():
                entry[target] = {"mae": _fold_mean(done, f"{gamma}_{alpha}", target, all_folds), "gamma": gamma, "alpha": alpha}
        print(f"{defect_type} {variant}: " + ", ".join(
            f"{t} {content[variant][t]['mae']:.3f} (gamma {content[variant][t]['gamma']:g}, alpha {content[variant][t]['alpha']:g})"
            for t in TARGET_VARIABLES), flush=True)
        _write(name, content)


# ---------------------------------------------------------------------------------------------------
# MLP with a modified set of input parameters (Table 3 hyperparameters)

def _neural_fit(X_train, y_train, X_test, y_test, params):
    """Test and train MAE of an MLP; standardized inputs and target as in cv_models.train."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    scaler_X, scaler_y = StandardScaler().fit(X_train), StandardScaler().fit(y_train.reshape(-1, 1))
    with threadpool_limits(1):
        estimator = MLPRegressor(**params).fit(scaler_X.transform(X_train), scaler_y.transform(y_train.reshape(-1, 1)).ravel())

    def predicted(A):
        return scaler_y.inverse_transform(estimator.predict(scaler_X.transform(A)).reshape(-1, 1)).ravel()
    return mae(y_test, predicted(X_test)), mae(y_train, predicted(X_train)), int(estimator.n_iter_)


def _neural_fold(X, Xs, y, ys, fold, params):
    """Test and train MAE of one fold."""
    train_index, test_index = split(X, fold)
    return _neural_fit(np.vstack([X[train_index], Xs]), np.concatenate([y[train_index], ys]), X[test_index], y[test_index], params)


def _neural_variants(name, defect_type, target_variable, variants, jobs):
    """variants: {variant name: (X, Xs)}; trains the 10 folds of each with the Table 3 MLP hyperparameters
    of the Atomic Descriptor. Finished folds are kept in the TOML file, so the run can be continued."""
    from joblib import Parallel, delayed
    descriptor = "sic_no_wyckoff"
    data, data_single = load_datasets(descriptor, defect_type)
    y, ys = data[target_variable].to_numpy(), data_single[target_variable].to_numpy()
    params = hyperparameters(descriptor, defect_type, target_variable, "neural", "standard")
    path = OUT_DIR / f"{name}.toml"
    content = toml.load(path) if path.exists() else {}
    content.update({"descriptor": descriptor, "defect_type": defect_type, "target_variable": target_variable,
                    "hyperparameters": params})
    todo = [(variant, fold) for variant in variants for fold in range(1, N_SPLITS + 1)
            if str(fold) not in content.get(variant, {}).get("folds", {})]
    results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(lambda v, f: (v, f) + _neural_fold(*variants[v], y, ys, f, params))(variant, fold) for variant, fold in todo)
    for variant, fold, test, train, n_iter in results:
        entry = content.setdefault(variant, {"folds": {}})
        entry["folds"][str(fold)] = {"test": test, "train": train, "n_iter": n_iter}
        if len(entry["folds"]) == N_SPLITS:
            entry["mae"] = float(np.mean([f["test"] for f in entry["folds"].values()]))
            entry["mae_train"] = float(np.mean([f["train"] for f in entry["folds"].values()]))
        print(f"{variant} fold {fold}: test MAE {test:.4f}", flush=True)
        _write(name, content)
    for variant in variants:
        print(f"{defect_type} {target_variable} {variant}: {content[variant].get('mae', float('nan')):.3f}")


def ablation_neural(defect_type, target_variable, jobs):
    descriptor = "sic_no_wyckoff"
    data, data_single = load_datasets(descriptor, defect_type)
    columns = component_columns(descriptor)
    variants = {}
    for variant, dropped in [("full", [])] + [(f"without_{c}", [c]) for c in COMPONENTS]:
        features = [f for f in FEATURES[descriptor] if not any(f in columns[c] for c in dropped)]
        variants[variant] = (data[features].to_numpy(dtype=float), data_single[features].to_numpy(dtype=float))
    _neural_variants(f"ablation_neural_{defect_type}_{target_variable}", defect_type, target_variable, variants, jobs)


def elements_neural(defect_type, target_variable, jobs):
    data, data_single = load_datasets("sic_no_wyckoff", defect_type)
    variants = {r: (element_features(data, r), element_features(data_single, r)) for r in ELEMENT_REPRESENTATIONS}
    _neural_variants(f"elements_neural_{defect_type}_{target_variable}", defect_type, target_variable, variants, jobs)


def leave_element_out_neural(defect_type, target_variable, jobs):
    """As leave_element_out, for the MLP with the Table 3 hyperparameters of the Atomic Descriptor: for each
    extrinsic element, the double defects that contain it are left out of the training data and predicted.
    Finished fits are kept in the TOML file, so the run can be continued."""
    from joblib import Parallel, delayed
    descriptor = "sic_no_wyckoff"
    data, data_single = load_datasets(descriptor, defect_type)
    y, ys = data[target_variable].to_numpy(), data_single[target_variable].to_numpy()
    a, b = data["vac_sub_defect"].to_numpy(), data["vac_sub_defect_2"].to_numpy()
    elements = sorted(int(z) for z in set(np.abs(np.concatenate([a, b]))) if z not in (6, 14))
    params = hyperparameters(descriptor, defect_type, target_variable, "neural", "standard")
    representations = ["atomic_number", "properties"]
    features = {r: (element_features(data, r), element_features(data_single, r)) for r in representations}
    name = f"leave_element_out_neural_{defect_type}_{target_variable}"
    path = OUT_DIR / f"{name}.toml"
    content = toml.load(path) if path.exists() else {}
    content.update({"defect_type": defect_type, "target_variable": target_variable, "hyperparameters": params})

    def fit(representation, z):
        X, Xs = features[representation]
        test = (np.abs(a) == z) | (np.abs(b) == z)
        return (representation, z, int(test.sum())) + _neural_fit(np.vstack([X[~test], Xs]), np.concatenate([y[~test], ys]),
                                                                   X[test], y[test], params)
    todo = [(r, z) for z in elements for r in representations if ELEMENTS[z][0] not in content.get(r, {}).get("elements", {})]
    results = Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(fit)(r, z) for r, z in todo)
    for representation, z, n, test, train, n_iter in results:
        entry = content.setdefault(representation, {"elements": {}})
        entry["elements"][ELEMENTS[z][0]] = {"n": n, "test": test, "train": train, "n_iter": n_iter}
        if len(entry["elements"]) == len(elements):
            total = sum(e["n"] for e in entry["elements"].values())
            entry["n_predictions"] = total
            entry["mae"] = float(sum(e["n"] * e["test"] for e in entry["elements"].values()) / total)
        print(f"{representation} {ELEMENTS[z][0]}: test MAE {test:.3f} ({n} double defects), train MAE {train:.3f}", flush=True)
        _write(name, content)
    for representation in representations:
        print(f"{defect_type} {target_variable} {representation}: {content[representation].get('mae', float('nan')):.3f}")


def elements_kernel(defect_type, jobs):
    """Kernel ridge with the full (gamma, alpha) grid for each element representation and scaling."""
    data, data_single = load_datasets("sic_no_wyckoff", defect_type)
    Y, Ys = _targets(data, data_single)
    name = f"elements_kernel_{defect_type}"
    content = {"defect_type": defect_type}
    for representation in ["atomic_number"] + list(ELEMENT_REPRESENTATIONS):
        X, Xs = element_features(data, representation), element_features(data_single, representation)
        for scaling in ("unscaled", "standard", "normal"):
            scores = kernel_cv(X, Xs, Y, Ys, scaling=scaling, jobs=jobs)
            content[f"{representation}_{scaling}"] = dict(_best(scores, KERNEL_GAMMAS, KERNEL_ALPHAS), n_features=X.shape[1])
            print(f"{defect_type} {representation} {scaling}: " + ", ".join(
                f"{t} {content[f'{representation}_{scaling}'][t]['mae']:.3f}" for t in TARGET_VARIABLES), flush=True)
            _write(name, content)


# Leave-one-element-out test: reduced (gamma, alpha) grid and the (representation, scaling) cases
LEAVE_OUT_GAMMAS = [1 / 59, 0.01, 0.1, 0.2, 1.0, 10.0]
LEAVE_OUT_ALPHAS = [1e-7, 1e-5, 1e-3, 1e-1, 1.0]
LEAVE_OUT_CASES = [("atomic_number", "unscaled"), ("period_group", "standard"), ("properties", "standard")]


def _leave_out_task(X, Xs, Y, Ys, test, scaling):
    """Sums of absolute errors [gamma, alpha, target] for the double defects `test`, which are left out of
    the training data, and for the prediction of the training mean; the number of left-out defects."""
    import warnings
    warnings.filterwarnings("ignore", category=scipy.linalg.LinAlgWarning)
    X_train, Y_train, X_test, Y_test = np.vstack([X[~test], Xs]), np.vstack([Y[~test], Ys]), X[test], Y[test]
    x_shift, x_scale = _scalers(scaling, X_train)
    y_shift, y_scale = _scalers(scaling, Y_train)
    X_train, X_test, Y_scaled = (X_train - x_shift) / x_scale, (X_test - x_shift) / x_scale, (Y_train - y_shift) / y_scale
    D2, D2_test = euclidean_distances(X_train, squared=True), euclidean_distances(X_test, X_train, squared=True)
    errors = np.full((len(LEAVE_OUT_GAMMAS), len(LEAVE_OUT_ALPHAS), Y.shape[1]), np.nan)
    for i, gamma in enumerate(LEAVE_OUT_GAMMAS):
        K, K_test = np.exp(-gamma * D2), np.exp(-gamma * D2_test)
        for j, alpha in enumerate(LEAVE_OUT_ALPHAS):
            A = K.copy()
            A.flat[::len(A) + 1] += alpha
            coef = _solve(A, Y_scaled)
            if coef is not None:
                errors[i, j] = np.abs(K_test @ coef * y_scale + y_shift - Y_test).sum(axis=0)
    return errors, np.abs(Y_train.mean(axis=0) - Y_test).sum(axis=0), int(test.sum())


def leave_element_out(defect_type, jobs):
    """Kernel ridge when all double defects that contain one extrinsic element are left out of the training
    data and predicted, for each extrinsic element in turn; the single defects (also those of the element)
    stay in the training data, as in the protocol of the paper. The MAE over all these predictions is given at
    the hyperparameters selected in the 10-fold cross-validation (elements_kernel_<defect type>.toml, which
    must exist) and at the best point of a reduced grid, which is a lower bound since it is selected on the
    predictions themselves."""
    from joblib import Parallel, delayed
    data, data_single = load_datasets("sic_no_wyckoff", defect_type)
    Y, Ys = _targets(data, data_single)
    a, b = data["vac_sub_defect"].to_numpy(), data["vac_sub_defect_2"].to_numpy()
    elements = sorted(int(z) for z in set(np.abs(np.concatenate([a, b]))) if z not in (6, 14))
    selected = toml.load(OUT_DIR / f"elements_kernel_{defect_type}.toml")
    name = f"leave_element_out_{defect_type}"
    content = {"defect_type": defect_type, "elements": [ELEMENTS[z][0] for z in elements],
               "gammas": LEAVE_OUT_GAMMAS, "alphas": LEAVE_OUT_ALPHAS}
    for representation, scaling in LEAVE_OUT_CASES:
        X, Xs = element_features(data, representation), element_features(data_single, representation)
        results = Parallel(n_jobs=jobs)(delayed(_leave_out_task)(X, Xs, Y, Ys, (np.abs(a) == z) | (np.abs(b) == z), scaling)
                                        for z in elements)
        n = sum(r[2] for r in results)
        mae_grid = sum(r[0] for r in results) / n
        entry = {"n_predictions": n}
        for t, target in enumerate(TARGET_VARIABLES):
            grid = mae_grid[:, :, t]
            i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
            cv = selected[f"{representation}_{scaling}"][target]
            ci = [k for k, g in enumerate(LEAVE_OUT_GAMMAS) if np.isclose(g, cv["gamma"])]
            cj = [k for k, al in enumerate(LEAVE_OUT_ALPHAS) if np.isclose(al, cv["alpha"])]
            entry[target] = {"mae_mean_predictor": float(sum(r[1] for r in results)[t] / n),
                             "mae_best": float(grid[i, j]), "gamma_best": LEAVE_OUT_GAMMAS[i], "alpha_best": LEAVE_OUT_ALPHAS[j],
                             "gamma_cv": cv["gamma"], "alpha_cv": cv["alpha"],
                             "mae_cv": float(grid[ci[0], cj[0]]) if ci and cj else float("nan"),
                             "mae_grid": [[float(v) for v in row] for row in grid],
                             "mae_cv_per_element": {ELEMENTS[z][0]: float(r[0][ci[0], cj[0], t] / r[2]) for z, r in zip(elements, results)}
                             if ci and cj else {}}
            print(f"{defect_type} {representation} {scaling} {target}: MAE {entry[target]['mae_cv']:.3f} at the cross-validation "
                  f"hyperparameters, {entry[target]['mae_best']:.3f} at the best grid point, "
                  f"{entry[target]['mae_mean_predictor']:.3f} for the training mean ({n} predictions)", flush=True)
        content[f"{representation}_{scaling}"] = entry
        _write(name, content)


# ---------------------------------------------------------------------------------------------------
# Permutation importance of the four best models

def permutation(repeats, seed):
    """Increase of the test MAE when the values of one component are permuted among the test samples
    (all columns of a component together), averaged over the folds and `repeats` permutations."""
    content = {"repeats": repeats, "seed": seed}
    for (defect_type, target_variable), (descriptor, model, scaling) in BEST.items():
        features = FEATURES[descriptor]
        columns = component_columns(descriptor)
        data, data_single = load_datasets(descriptor, defect_type)
        rng = np.random.default_rng(seed)
        base, permuted = [], {c: [] for c in COMPONENTS}
        for fold in range(1, N_SPLITS + 1):
            path = weights_path(descriptor, defect_type, target_variable, model, scaling, fold)
            if not path.exists():
                sys.exit(f"{path} is missing (the weights of the four best models are part of the repository)")
            with np.load(path) as stored:
                weights = dict(stored)
            meta = json.loads(str(weights.pop("meta")))
            train_data, test_data = frames(data, data_single, *split(data, fold))
            X_train, X_test = train_data[features].to_numpy(dtype=float), test_data[features].to_numpy(dtype=float)
            y_test = test_data[target_variable].to_numpy()
            base.append(mae(y_test, predict(weights, meta, X_test, X_train)))
            for component in COMPONENTS:
                index = [features.index(f) for f in columns[component]]
                for _ in range(repeats):
                    X_permuted = X_test.copy()
                    X_permuted[:, index] = X_test[rng.permutation(len(X_test))][:, index]
                    permuted[component].append(mae(y_test, predict(weights, meta, X_permuted, X_train)))
        entry = {"descriptor": descriptor, "model": model, "scaling": scaling, "mae": float(np.mean(base))}
        for component in COMPONENTS:
            entry[component] = float(np.mean(permuted[component]))
        content[f"{defect_type}_{target_variable}"] = entry
        print(f"{defect_type} {target_variable} ({descriptor}, {model}): MAE {entry['mae']:.3f}; permuted: "
              + ", ".join(f"{c} {entry[c]:.3f}" for c in COMPONENTS), flush=True)
    _write("permutation", content)


# ---------------------------------------------------------------------------------------------------

LABELS = {"vacancy-substitutional": "Vacancy-Subst.", "interstitial": "Interstitial"}
ROWS = [("constant", "None (mean of training data)"), ("full", "Atomic Descriptor"),
        ("without_species", "Without atomic numbers"), ("without_distance", "Without distance"),
        ("without_charge", "Without charge"), ("without_spin", "Without spin")]
CASES = [(d, t) for d in DEFECT_TYPES for t in TARGET_VARIABLES]
MISSING = "--"


def _load(name):
    path = OUT_DIR / f"{name}.toml"
    return toml.load(path) if path.exists() else {}


def _number(value, digits=3):
    return MISSING if value is None else f"{value:.{digits}f}"


def _power(value):
    """LaTeX for a grid value of alpha or gamma."""
    if value is None:
        return MISSING
    for label, known in ((r"\sfrac{1}{59}", 1 / 59), (r"\sfrac{1}{15}", 1 / 15), (r"\sfrac{1}{5}", 1 / 5), ("0", 0.0)):
        if abs(value - known) < 1e-12:
            return f"${label}$"
    return f"$10^{{{int(round(np.log10(value)))}}}$"


def _kernel_entry(ablation, defect_type, key, target):
    """(MAE, gamma, alpha) of one row of the kernel ridge ablation, None where not (yet) computed."""
    content = ablation[defect_type]
    if key == "constant":
        return content.get("constant", {}).get(target), None, None
    entry = content.get(key, {}).get(target)
    return (entry["mae"], entry["gamma"], entry["alpha"]) if entry else (None, None, None)


def _save(name, lines):
    path = ensure_dir(TABLES_DIR) / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(RESULTS_DIR)}")


def tables():
    """LaTeX tabulars (without captions) of all analyses; entries not computed are shown as --."""
    ablation = {d: _load(f"ablation_kernel_{d}") for d in DEFECT_TYPES}
    neural = _load("ablation_neural_vacancy-substitutional_FE")

    # Main paper: kernel ridge MAEs with one component removed
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{Vacancy-Subst.}} & \multicolumn{2}{c}{\textbf{Interstitial}} \\",
             r"\cmidrule(r){2-3} \cmidrule(r){4-5}",
             r"\textbf{Input parameters} & \textbf{FE} & \textbf{ZPL} & \textbf{FE} & \textbf{ZPL} \\", r"\midrule"]
    for key, label in ROWS:
        lines.append(f"{label} & " + " & ".join(_number(_kernel_entry(ablation, d, key, t)[0]) for d, t in CASES) + r" \\")
        if key == "full":
            lines.append(r"\midrule")
    _save("feature_ablation.tex", lines + [r"\bottomrule", r"\end{tabular}"])

    # Supplementary: kernel ridge ablation with the selected hyperparameters
    lines = [r"\begin{tabular}{l" + "ccc" * 4 + "}", r"\toprule",
             r" & \multicolumn{6}{c}{\textbf{Vacancy-Subst.}} & \multicolumn{6}{c}{\textbf{Interstitial}} \\",
             r"\cmidrule(r){2-7} \cmidrule(r){8-13}",
             " & " + " & ".join(r"\multicolumn{3}{c}{\textbf{%s}}" % t for _ in DEFECT_TYPES for t in TARGET_VARIABLES) + r" \\",
             r"\cmidrule(r){2-4} \cmidrule(r){5-7} \cmidrule(r){8-10} \cmidrule(r){11-13}",
             r"\textbf{Input parameters}" + r" & \textbf{MAE} & $\gamma$ & $\alpha$" * 4 + r" \\", r"\midrule"]
    for key, label in ROWS:
        cells = []
        for defect_type, target in CASES:
            value, gamma, alpha = _kernel_entry(ablation, defect_type, key, target)
            cells += [_number(value), "" if key == "constant" else _power(gamma), "" if key == "constant" else _power(alpha)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if key == "full":
            lines.append(r"\midrule")
    _save("feature_ablation_kernel.tex", lines + [r"\bottomrule", r"\end{tabular}"])

    # Supplementary: MLP ablation, test and training MAE
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"\textbf{Input parameters} & \textbf{Test MAE} & \textbf{Training MAE} \\", r"\midrule"]
    for key, label in ROWS[1:]:
        entry = neural.get(key, {})
        lines.append(f"{label} & {_number(entry.get('mae'))} & {_number(entry.get('mae_train'))}" + r" \\")
        if key == "full":
            lines.append(r"\midrule")
    _save("feature_ablation_neural.tex", lines + [r"\bottomrule", r"\end{tabular}"])

    # Supplementary: permutation importance of the four best models
    perm = _load("permutation")
    names = {"neural": "MLP", "kernel": "Kernel ridge"}
    descriptors = {"sic_no_wyckoff": "Atomic", "sic_wyckoff": "Wyckoff Coordinate"}
    lines = [r"\begin{tabular}{lllccccc}", r"\toprule",
             r" & & & & \multicolumn{4}{c}{\textbf{MAE with permuted component}} \\", r"\cmidrule(r){5-8}",
             r"\textbf{Defect Type} & \textbf{Energy} & \textbf{Model, descriptor} & \textbf{MAE} & \textbf{Atomic numbers} & \textbf{Distance} & \textbf{Charge} & \textbf{Spin} \\",
             r"\midrule"]
    for defect_type, target in CASES:
        entry = perm.get(f"{defect_type}_{target}", {})
        model = f"{names[BEST[defect_type, target][1]]}, {descriptors[BEST[defect_type, target][0]]}"
        lines.append(f"{LABELS[defect_type]} & {target} & {model} & {_number(entry.get('mae'))} & "
                     + " & ".join(_number(entry.get(c)) for c in COMPONENTS) + r" \\")
    _save("feature_permutation.tex", lines + [r"\bottomrule", r"\end{tabular}"])

    # Supplementary: element representations
    kernel = _load("elements_kernel_vacancy-substitutional")
    neural_elements = _load("elements_neural_vacancy-substitutional_FE")
    representations = [("atomic_number", "Atomic number (Atomic Descriptor)", 5),
                       ("period_group", "Period, group", 9),
                       ("properties", "Valence electrons, electronegativity, covalent radius, ionization energy", 13),
                       ("period_group_properties", "All of the above elemental properties", 17)]
    scalings = [("unscaled", "U"), ("standard", "S"), ("normal", "N")]
    lines = [r"\begin{tabular}{p{6.2cm}c" + "ccc" * 2 + "c}", r"\toprule",
             r" & & \multicolumn{3}{c}{\textbf{KR, FE}} & \multicolumn{3}{c}{\textbf{KR, ZPL}} & \textbf{MLP, FE} \\",
             r"\cmidrule(r){3-5} \cmidrule(r){6-8} \cmidrule(r){9-9}",
             r"\textbf{Representation of the elements} & \textbf{$N$} & " + " & ".join(rf"\textbf{{{s}}}" for _ in TARGET_VARIABLES for _, s in scalings) + r" & \textbf{S} \\",
             r"\midrule"]
    table3_mlp = toml.load(RESULTS_DIR / "sic_no_wyckoff" / "vacancy-substitutional" / "FE" / "cv_scores.toml")["neural"]["mean_test"]
    for key, label, n in representations:
        cells = [_number(kernel.get(f"{key}_{scaling}", {}).get(target, {}).get("mae")) for target in TARGET_VARIABLES for scaling, _ in scalings]
        mlp = table3_mlp if key == "atomic_number" else neural_elements.get(key, {}).get("mae")
        lines.append(f"{label} & {n} & " + " & ".join(cells) + f" & {_number(mlp)}" + r" \\")
        if key == "atomic_number":
            lines.append(r"\midrule")
    _save("feature_elements.tex", lines + [r"\bottomrule", r"\end{tabular}"])

    # Supplementary: cost of MLIP relaxations. CPU: timings_cpu.json of a dedicated node (timings/run.sh cpu)
    # if there is one, otherwise the runs of mlip_timing.py relax on this machine; GPU: timings_gpu.json.
    timing = RESULTS_DIR / "mlip_timing"

    def node(kind):
        path = timing / f"timings_{kind}.json"
        return json.loads(path.read_text(encoding="utf-8"))["relax"] if path.exists() else {}
    cpu, gpu = node("cpu"), node("gpu")
    relax = {}
    for name in ("chgnet", "mace"):
        local = timing / f"relax_{name}.toml"
        relax[name] = (cpu.get(name) or (toml.load(local) if local.exists() else {}), gpu.get(f"{name}_cuda", {}))
    defects = [("Vac_C", r"V$_\mathrm{C}$"), ("Vac_Si+Vac_C", r"V$_\mathrm{Si}$V$_\mathrm{C}$"),
               ("Vac_Si+N_C", r"V$_\mathrm{Si}$N$_\mathrm{C}$"), ("Vac_Si+Int_C", r"V$_\mathrm{Si}$C$_\mathrm{i}$")]
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{\textbf{CHGNet}} & \multicolumn{4}{c}{\textbf{MACE-MP-0}} \\", r"\cmidrule(r){2-5} \cmidrule(r){6-9}",
             " &" + r" \multicolumn{2}{c}{\textbf{CPU}} & \multicolumn{2}{c}{\textbf{GPU}}".join(["", " &", r" \\"]),
             r"\cmidrule(r){2-3} \cmidrule(r){4-5} \cmidrule(r){6-7} \cmidrule(r){8-9}",
             r"\textbf{Defect}" + r" & \textbf{Steps} & \textbf{Time (s)}" * 4 + r" \\", r"\midrule"]
    for key, label in defects:
        cells = []
        for name in ("chgnet", "mace"):
            for results, time_key, digits in zip(relax[name], ("cpu_s", "wall_s"), (0, 1)):
                entry = results.get(key, {})
                cells += [str(entry["steps"]) + ("" if entry.get("converged", True) else r"$^*$") if entry else MISSING,
                          _number(entry.get(time_key), digits)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    _save("mlip_timing.tex", lines + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ablation-kernel")
    p.add_argument("--defect_type", choices=DEFECT_TYPES, required=True)
    p.add_argument("--grid", choices=["full", "local"], default="full",
                   help="full: the (gamma, alpha) grid of the paper; local: LOCAL_GRID, one fit at a time")
    p.add_argument("--jobs", type=int, default=1, help="processes (full grid) or threads (local grid)")
    for command in ("ablation-neural", "elements-neural", "leave-element-out-neural"):
        p = sub.add_parser(command)
        p.add_argument("--defect_type", choices=DEFECT_TYPES, required=True)
        p.add_argument("--target_variable", choices=TARGET_VARIABLES, required=True)
        p.add_argument("--jobs", type=int, default=1)
    for command in ("elements", "leave-element-out"):
        p = sub.add_parser(command)
        p.add_argument("--defect_type", choices=DEFECT_TYPES, required=True)
        p.add_argument("--jobs", type=int, default=1)
    p = sub.add_parser("permutation")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    sub.add_parser("tables")
    args = parser.parse_args()
    if args.command == "ablation-kernel":
        ablation_kernel(args.defect_type, args.grid, args.jobs)
    elif args.command == "ablation-neural":
        ablation_neural(args.defect_type, args.target_variable, args.jobs)
    elif args.command == "elements-neural":
        elements_neural(args.defect_type, args.target_variable, args.jobs)
    elif args.command == "leave-element-out-neural":
        leave_element_out_neural(args.defect_type, args.target_variable, args.jobs)
    elif args.command == "elements":
        elements_kernel(args.defect_type, args.jobs)
    elif args.command == "leave-element-out":
        leave_element_out(args.defect_type, args.jobs)
    elif args.command == "permutation":
        permutation(args.repeats, args.seed)
    else:
        tables()
