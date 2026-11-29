# compare Benchmark SC/OC labels to the OC/SC prediction of the
# per-electron flip function learnt by the constrained classifier

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from benchmark_4 import KappaLightning
from iwpc.learn_dist.kernels.gaussian_kernel import GaussianKernel
from pathlib import Path

from iwpc.symmetries.symmetrized_model import SymmetrizedModel
from iwpc.symmetries.finite_group_action import FiniteGroupAction
from iwpc.symmetries.lambda_action import LambdaAction
import numpy as np
import torch
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from iwpc.encodings.trivial_encoding import TrivialEncoding
from iwpc.encodings.exponential_encoding import ExponentialEncoding
import matplotlib.pyplot as plt
from iwpc.learn_dist.kernels.finite_kernel import FiniteKernel
from iwpc.data_modules.pandas_directory_data_module_builder import PandasDirDataModuleBuilder
import pandas as pd
from iwpc.learn_dist.kernels.gaussian_kernel import GaussianKernel
from iwpc.models.utils import basic_model_factory
from iwpc.models.layers import ConstantScaleLayer, LambdaLayer

# path1 = "benchmark_logs/dielectron/version_25/checkpoints/epoch=571-step=12584.ckpt"
# benchmark = "data/Benchmark"

# path1 = "benchmark_logs/opendata/version_8/checkpoints/epoch=806-step=17754.ckpt"
# benchmark = "data/OpenData"

path1 = "benchmark_logs/data/version_2/checkpoints/epoch=1856-step=256266.ckpt"
benchmark = "data/OpenDataData"


def convert_to_prob(kappa):
    return 1 - (1 / (1 + np.exp(-kappa)))


def load_benchmark(path):
    return pd.concat(
        [pd.read_pickle(f) for f in sorted(Path(path).glob("file_*.pkl"))],
        ignore_index=True,
    )


def hdata(x, bins, weights=None):
    h, edges = np.histogram(x, bins=bins, weights=weights)
    n, _ = np.histogram(x, bins=bins)
    err = np.where(n > 0, np.sqrt(np.abs(h)), 0.0)
    centers = (edges[:-1] + edges[1:]) / 2
    return h, err, centers, edges



if __name__ == "__main__":
    df = load_benchmark(benchmark)

    module = KappaLightning.load_from_checkpoint(path1, map_location="cpu")
    module.eval()
    module.cpu()

    cond1 = torch.tensor(df[["l1_q_over_pt", "l1_eta"]].values, dtype=torch.float32)
    cond2 = torch.tensor(df[["l2_q_over_pt", "l2_eta"]].values, dtype=torch.float32)
    with torch.no_grad():
        kappa1 = module.forward(cond1).numpy()[:, 0]
        kappa2 = module.forward(cond2).numpy()[:, 0]

    prob_1 = convert_to_prob(kappa1)
    prob_2 = convert_to_prob(kappa2)

    # per-event probability of the SC/OC outcome given each electron's individual flip probability
    w_sc = prob_1*(1-prob_2) + prob_2*(1-prob_1)
    w_oc = prob_1*prob_2 + (1-prob_1)*(1-prob_2)

    reco_same_charge = df["same_charge"].values.astype(bool)
    weights = df["weight"].values
    weight_sc = weights * w_sc
    weight_oc = weights * w_oc

    df["l1_pt"] = 1 / df["l1_q_over_pt"].abs()
    df["l2_pt"] = 1 / df["l2_q_over_pt"].abs()


    variables = [
        (df["l1_pt"].values,
         np.geomspace(30e3, 1e5, 12), r"$p_T(\ell_1)$ [MeV]"),
        (df["l1_eta"].values,
         np.linspace(-2.5, 2.5, 12), r"$\eta(\ell_1)$"),
        (df["l2_pt"].values,
         np.geomspace(20e3, 1e5, 12), r"$p_T(\ell_2)$ [MeV]"),
        (df["l2_eta"].values,
         np.linspace(-2.5, 2.5, 12), r"$\eta(\ell_2)$"),
    ]

    LABEL_FONTSIZE = 18
    TICK_FONTSIZE = 14
    LEGEND_FONTSIZE = 18

    fig = plt.figure(figsize=(12, 10))
    outer = fig.add_gridspec(2, 2, hspace=0.18, wspace=0.22)

    legend_handles, legend_labels = None, None

    for i, (x, bins, xlabel) in enumerate(variables):
        inner = outer[i // 2, i % 2].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax_top = fig.add_subplot(inner[0])
        ax_bot = fig.add_subplot(inner[1])

        h_true_sc, err_true_sc, centers, edges = hdata(x[reco_same_charge], bins, weights[reco_same_charge])
        h_true_oc, err_true_oc, _, _ = hdata(x[~reco_same_charge], bins, weights[~reco_same_charge])

        h_pred_sc, err_pred_sc, _, _ = hdata(x, bins, weight_sc)
        h_pred_oc, err_pred_oc, _, _ = hdata(x, bins, weight_oc)

        for h, err, color, label in [
            (h_true_sc, err_true_sc, "black", r"$\mathrm{Data ~SC}$"),
            (h_true_oc, err_true_oc, "purple", r"$\mathrm{Data ~OC}$"),
            (h_pred_sc, err_pred_sc, "red", r"$\mathrm{Learnt~SC}$"),
            (h_pred_oc, err_pred_oc, "gold", r"$\mathrm{Learnt~OC}$"),
        ]:
            ax_top.stairs(h, edges, color=color, linewidth=1.5, label=label)
            ax_top.errorbar(centers, h, yerr=err, fmt="none", color=color, capsize=2, elinewidth=0.8)

        if bins[0] > 0:
            ax_top.set_xscale("log")
        ax_top.set_ylabel(r"$\mathrm{Events}$", fontsize=LABEL_FONTSIZE)
        ax_top.set_yscale("log")
        ax_top.tick_params(labelsize=TICK_FONTSIZE)
        ax_top.set_xticklabels([])

        if legend_handles is None:
            legend_handles, legend_labels = ax_top.get_legend_handles_labels()

        for h, err, ref, ref_err, color in [
            (h_pred_sc, err_pred_sc, h_true_sc, err_true_sc, "red"),
            (h_pred_oc, err_pred_oc, h_true_oc, err_true_oc, "gold"),
        ]:
            ref_safe = np.where(ref > 0, ref, np.nan)
            ratio = (ref - h) / ref_safe
            ratio_err = np.sqrt((err / ref_safe) ** 2 + (h * ref_err / ref_safe ** 2) ** 2)
            ax_bot.errorbar(centers, ratio, yerr=ratio_err, fmt="o", color=color, capsize=2, markersize=3, linewidth=0.8)

        if bins[0] > 0:
            ax_bot.set_xscale("log")
        ax_bot.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax_bot.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
        ax_bot.set_ylabel(r"$(\mathrm{Data}-\mathrm{Learnt})/\mathrm{Data}$", fontsize=LABEL_FONTSIZE * 0.6)
        ax_bot.set_ylim(-0.2, 0.2)
        ax_bot.tick_params(labelsize=TICK_FONTSIZE)

    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=4, fontsize=LEGEND_FONTSIZE, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), pad=0.6)

    out = Path("closureopendatacopy.png")
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
