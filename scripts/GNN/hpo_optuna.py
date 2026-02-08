#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import optuna


def run_once(
    pybin: str, script: str, train: str, val: str, test: str, params: dict, base_save_dir: str
) -> dict:
    """Launch hyper_mpnn.py with a trial's params; return dict from report.json."""
    trial_dir = os.path.join(base_save_dir, f"trial_{uuid.uuid4().hex[:8]}")
    os.makedirs(trial_dir, exist_ok=True)

    # Build CLI
    cmd = [
        pybin,
        script,
        "--train",
        train,
        "--val",
        val,
        "--test",
        test,
        "--save_dir",
        trial_dir,
        "--epochs",
        str(params["epochs"]),
        "--batch_size",
        str(params["batch_size"]),
        "--layers",
        str(params["layers"]),
        "--hidden",
        str(params["hidden"]),
        "--lr",
        str(params["lr"]),
        "--weight_decay",
        str(params["wd"]),
        "--dropout",
        str(params["dropout"]),
        "--edrop",
        str(params["edrop"]),
        "--hedrop",
        str(params["hedrop"]),
        "--aux_weight",
        str(params["aux_weight"]),
        "--seed",
        str(params["seed"]),
    ]

    # boolean/categorical toggles
    if params["prenorm"]:
        cmd.append("--prenorm")
    if params["target_scale"]:
        cmd.append("--target_scale")
    if params["early_stop"]:
        cmd.append("--early_stop")
    if params["ema_eval"]:
        cmd += ["--ema_eval", "--ema_decay", str(params["ema_decay"])]
    else:
        cmd += ["--ema_decay", "0.0"]

    # calibrator
    if params["use_calibrator"]:
        cmd += [
            "--use_calibrator",
            "--calib_lr_mult",
            str(params["calib_lr_mult"]),
            "--calib_reg",
            str(params["calib_reg"]),
        ]
        if params["calib_positive"]:
            cmd.append("--calib_positive")

    # (optionally) ablations for edges/hyperedges
    if params["no_dative"]:
        cmd.append("--no_dative")
    if params["no_site"]:
        cmd.append("--no_site")

    # Launch
    try:
        # Stream stdout live so you can watch progress; suppress if you prefer.
        proc = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Training script failed with code {proc.returncode}")
    except Exception as e:
        # Cleanup directory on failure and re-raise
        shutil.rmtree(trial_dir, ignore_errors=True)
        raise e

    # Read report.json
    report_path = os.path.join(trial_dir, "report.json")
    if not os.path.exists(report_path):
        # If missing, treat as failure
        shutil.rmtree(trial_dir, ignore_errors=True)
        raise FileNotFoundError(f"report.json not found in {trial_dir}")

    with open(report_path) as f:
        rep = json.load(f)

    # Keep the best runs; prune the rest
    if not params["keep_all"]:
        # keep only best.pt and report.json; delete heavy clutter if any
        for p in Path(trial_dir).iterdir():
            if p.name not in {"best.pt", "report.json"}:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        p.unlink()
                    except Exception:
                        pass

    return rep | {"_trial_dir": trial_dir}


def make_search_space(trial: optuna.Trial) -> dict:
    """Define Optuna search space."""
    # Core capacity
    layers = trial.suggest_int("layers", 2, 6)
    hidden = trial.suggest_categorical("hidden", [64, 96, 128, 160])
    dropout = trial.suggest_float("dropout", 0.05, 0.25)
    edrop = trial.suggest_float("edrop", 0.0, 0.10)
    hedrop = trial.suggest_float("hedrop", 0.0, 0.10)

    # Optim / regularization
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    wd = trial.suggest_float("wd", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 24, 32])
    epochs = trial.suggest_categorical("epochs", [40])

    # Inductive bias toggles
    prenorm = trial.suggest_categorical("prenorm", [False, True])
    target_scale = trial.suggest_categorical("target_scale", [True])
    early_stop = trial.suggest_categorical("early_stop", [True])

    # EMA
    ema_eval = trial.suggest_categorical("ema_eval", [True])
    ema_decay = trial.suggest_float("ema_decay", 0.990, 0.999, step=0.001)

    # Calibrator
    use_calibrator = trial.suggest_categorical("use_calibrator", [False])
    calib_positive = (
        trial.suggest_categorical("calib_positive", [True]) if use_calibrator else False
    )
    calib_lr_mult = trial.suggest_float("calib_lr_mult", 0.1, 0.5) if use_calibrator else 0.2
    calib_reg = trial.suggest_float("calib_reg", 1e-8, 1e-2, log=True) if use_calibrator else 0.0

    # Aux heads weight (light multi-task prior)
    aux_weight = trial.suggest_float("aux_weight", 0.05, 0.5)

    no_dative = trial.suggest_categorical("no_dative", [False])
    no_site = trial.suggest_categorical("no_site", [False])

    # Seed per trial for robustness
    seed = trial.suggest_int("seed", 1, 10)

    return dict(
        layers=layers,
        hidden=hidden,
        dropout=dropout,
        edrop=edrop,
        hedrop=hedrop,
        lr=lr,
        wd=wd,
        batch_size=batch_size,
        epochs=epochs,
        prenorm=prenorm,
        target_scale=target_scale,
        early_stop=early_stop,
        ema_eval=ema_eval,
        ema_decay=ema_decay,
        use_calibrator=use_calibrator,
        calib_positive=calib_positive,
        calib_lr_mult=calib_lr_mult,
        calib_reg=calib_reg,
        aux_weight=aux_weight,
        no_dative=no_dative,
        no_site=no_site,
        seed=seed,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--script", default="hyper_mpnn.py")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--study", default="hypermpnn_hpo")
    p.add_argument(
        "--storage",
        default=None,
        help="Optuna storage URL (e.g. sqlite:///hpo.db). If omitted, in-memory.",
    )
    p.add_argument("--n_trials", type=int, default=40)
    p.add_argument("--timeout", type=int, default=None)
    p.add_argument("--save_root", default="hpo_runs")
    p.add_argument(
        "--keep_all",
        action="store_true",
        help="Keep all trial dirs (default keeps only best.pt & report.json).",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="How many best trials to dump into the summary for later full training.",
    )
    args = p.parse_args()

    args = p.parse_args()

    os.makedirs(args.save_root, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        params = make_search_space(trial)
        params["keep_all"] = args.keep_all
        # each trial gets its own subdir
        trial_root = os.path.join(args.save_root, f"study_{args.study}")
        os.makedirs(trial_root, exist_ok=True)

        result = run_once(
            pybin=args.python,
            script=args.script,
            train=args.train,
            val=args.val,
            test=args.test,
            params=params,
            base_save_dir=trial_root,
        )
        # We minimize validation MAE
        best_val_mae = float(result["best_val"]["MAE"])
        # Report to Optuna; you can also add pruning here using intermediate values if desired.
        trial.set_user_attr("trial_dir", result["_trial_dir"])
        trial.set_user_attr("val_RMSE", result["best_val"]["RMSE"])
        trial.set_user_attr("val_Spearman", result["best_val"]["Spearman"])
        trial.set_user_attr("val_R2", result["best_val"]["R2"])
        trial.set_user_attr("test_MAE", result["test"]["MAE"])
        return best_val_mae

    study = optuna.create_study(
        study_name=args.study,
        storage=args.storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(multivariate=True, group=True),
    )
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout)

    print("Best trial:")
    bt = study.best_trial
    print(f"  value (val MAE): {bt.value:.6f}")
    print("  params:")
    for k, v in bt.params.items():
        print(f"    {k}: {v}")
    print("  attrs:")
    for k, v in bt.user_attrs.items():
        print(f"    {k}: {v}")

    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    complete_trials.sort(key=lambda t: t.value)
    top_k = min(args.top_k, len(complete_trials))
    top_trials = complete_trials[:top_k]

    # Build a JSON-friendly summary
    summ = {
        "best_value": bt.value,
        "best_params": bt.params,
        "best_attrs": bt.user_attrs,
        "top_k": top_k,
        "top_trials": [
            {
                "rank": i + 1,
                "value": float(t.value),
                "params": t.params,
                "attrs": t.user_attrs,
            }
            for i, t in enumerate(top_trials)
        ],
    }

    out_path = os.path.join(args.save_root, f"{args.study}_summary.json")
    with open(out_path, "w") as f:
        json.dump(summ, f, indent=2)
    print(f"Saved summary with top {top_k} trials to {out_path}")


if __name__ == "__main__":
    main()
