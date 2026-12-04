"""Command line configuration for KLARec."""
from __future__ import annotations

import argparse
import sys


def build_parser():
    p = argparse.ArgumentParser(description="KLARec sequential recommendation")
    # data
    p.add_argument("--dataset", type=str, default="ml-1m",
                   choices=["ml-1m", "ml-100k", "beauty", "beauty5", "video", "sports", "home"])
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--min_uc", type=int, default=5)
    p.add_argument("--min_sc", type=int, default=5)
    p.add_argument("--max_len", type=int, default=200)
    p.add_argument("--sliding_window", type=float, default=1.0)
    p.add_argument("--dt_scale", type=float, default=1.0,
                   help="divide raw second-level deltas by this before use")
    p.add_argument("--dt_log1p", action="store_true")
    p.add_argument("--dt_raw", action="store_true",
                   help="disable the time normalisation, i.e. feed raw seconds "
                        "(reproduces the saturated-gate bug; for ablation only)")
    # batching
    p.add_argument("--train_batch_size", type=int, default=128)
    p.add_argument("--eval_batch_size", type=int, default=256)
    # optimisation
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--max_grad_norm", type=float, default=5.0)
    # ---- cheap, standard training tricks (all off by default) ----
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="Label smoothing for the softmax CE (e.g. 0.1).")
    p.add_argument("--lr_schedule", type=str, default="none", choices=["none", "cosine"],
                   help="none = constant lr; cosine = linear warmup then cosine decay.")
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help=" >0 enables an exponential moving average of the weights "
                        "used for validation/test (e.g. 0.999).")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    # model
    p.add_argument("--variant", type=str, default="kla",
                   choices=["kla", "no_state_unc", "fixed_obs_prec", "det_mixer", "kla_orig"])
    p.add_argument("--time_features", type=str, default="none",
                   choices=["none", "add", "add_mlp"],
                   help="'add' adds w*log(1+dt) to the layer input (single learnable "
                        "vector); 'add_mlp' uses the older two-layer MLP encoder.")
    p.add_argument("--time_feat_hidden", type=int, default=0,
                   help="hidden width of the time-feature MLP (0 = hidden_units)")
    p.add_argument("--hidden_units", type=int, default=64)
    p.add_argument("--num_blocks", type=int, default=2)
    p.add_argument("--state_expansion", type=int, default=1,
                   help="N>1 switches to the KLA matrix belief state (N x D slots)")
    p.add_argument("--slot_init", type=str, default="uniform",
                   choices=["uniform", "ema"],
                   help="initialisation of the per-slot retention / process noise")
    p.add_argument("--slot_horizon_max", type=float, default=200.0,
                   help="longest memory horizon (steps) for --slot_init ema")
    p.add_argument("--obs_operator", type=str, default="slot",
                   choices=["slot", "slot_dim"],
                   help="'slot': c in R^N (literal KLA); 'slot_dim': c in R^{N x D}")
    p.add_argument("--readout_gate", action="store_true",
                   help="per-dimension gate on the slot mixture (matrix state only)")
    p.add_argument("--precision_mode", type=str, default="sequential",
                   choices=["sequential", "parallel"])
    p.add_argument("--time_aware", action="store_true")
    p.add_argument("--static_s2", action="store_true",
                   help="static learnable sigma^2 in the OU prior")
    p.add_argument("--kla_query_readout", action="store_true",
                   help="kla_orig: keep the native query readout y = q * mu")
    p.add_argument("--track_stats", action="store_true",
                   help="record per-layer precision statistics during eval")
    p.add_argument("--ou_drift", action="store_true",
                   help="non-stationary OU: add a free linear term w*dt to the prior "
                        "mean, mu^- = a*mu + w*dt (requires --time_aware).")
    p.add_argument("--ou_drift_mode", type=str, default="prior",
                   choices=["prior", "posterior", "both", "obs"],
                   help="where the time drift acts: 'prior' (Kalman predict, damped "
                        "by the gain), 'posterior' (state before readout, un-damped), "
                        "'both', or 'obs' (added to the observation value v).")
    p.add_argument("--ablate", type=str, default="full",
                   choices=["full", "dr", "tadr", "kalman_notime",
                            "kalman_td_constq", "kalman_timeq"],
                   help="decomposed ablation over (time decay, process noise, "
                        "precision propagation): dr = deterministic recurrence, "
                        "tadr = time-aware deterministic recurrence, kalman_notime = "
                        "Kalman with constant a/q, kalman_td_constq = time decay with "
                        "constant q, kalman_timeq = time-dependent q without time decay.")
    p.add_argument("--tau_ref", type=float, default=1.0,
                   help="normalise tau = log(1+dt/kappa) by this constant so that the "
                        "decay e^{-gamma*tau} is not saturated at initialisation "
                        "(ML-1M / ML-100K: ~15 for log-seconds, review data: ~4).")
    # evaluation / bookkeeping
    p.add_argument("--metric_ks", type=int, nargs="+", default=[10, 20, 50])
    p.add_argument("--val_iterations", type=int, default=500)
    p.add_argument("--early_stopping_patience", type=int, default=3)
    p.add_argument("--tag", type=str, default="kla")
    p.add_argument("--output_root", type=str, default="runs")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num_workers", type=int, default=0)
    return p


def parse_args(argv=None):
    """Parse CLI arguments and fill in the per-dataset defaults.

    ``--min_sc`` / ``--max_len`` / ``--val_iterations`` fall back to the values
    the LTCRec reference uses for each dataset, unless given explicitly.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    from .data import DATASETS
    spec = DATASETS[args.dataset]
    for flag, value in (("--min_sc", spec["min_sc"]),
                        ("--max_len", spec["max_len"]),
                        ("--val_iterations", spec["val_iterations"]),
                        ("--dt_scale", spec.get("dt_scale", 1.0)),
                        ("--dt_log1p", spec.get("dt_log1p", False))):
        if flag not in argv:
            setattr(args, flag[2:], value)

    if args.dt_raw:                     # ablation: put the bug back
        args.dt_scale, args.dt_log1p = 1.0, False
    if "--tag" not in argv:
        args.tag = args.dataset

    if args.device == "cuda" and not __import__("torch").cuda.is_available():
        args.device = "cpu"
    return args


