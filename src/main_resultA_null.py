
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path.cwd() / "data"

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

import mlflow
import hydra
import os

os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

from omegaconf import DictConfig, OmegaConf

from normalizar_nombres import (
    grupos_por_nombre,
    fuente_desde_nombre,
    seleccionar_variables_representativas
)


def asociacion_sigma_rho(
    M_sigma,
    M_tau,
    orig_id,
    sigma_max=None,
    umbrales=(0.5, 0.7, 0.8, 0.9, 0.95),
    top=0.01
):
    # --------------------------------------------------
    # 0. Validaciones
    # --------------------------------------------------
    M_sigma = np.asarray(M_sigma)
    M_tau = np.asarray(M_tau)
    orig_id = np.asarray(orig_id)

    if M_sigma.ndim != 2 or M_sigma.shape[0] != M_sigma.shape[1]:
        raise ValueError("M_sigma debe ser una matriz cuadrada.")

    if M_tau.shape != M_sigma.shape:
        raise ValueError("M_tau y M_sigma deben tener las mismas dimensiones.")

    if orig_id.ndim != 1 or len(orig_id) != M_sigma.shape[0]:
        raise ValueError("orig_id debe tener un identificador por nodo.")

    if not 0 < top <= 1:
        raise ValueError("top debe estar en el intervalo (0, 1].")

    if sigma_max is not None and not np.isfinite(sigma_max):
        raise ValueError("sigma_max debe ser finito o None.")

    if any(not 0 <= t <= 1 for t in umbrales):
        raise ValueError("Los umbrales deben estar entre 0 y 1.")

    # --------------------------------------------------
    # 1. Extraer pares únicos i < j
    # --------------------------------------------------
    iu = np.triu_indices_from(M_sigma, k=1)

    s, r = M_sigma[iu], M_tau[iu]

    valid = (
        np.isfinite(s)
        & np.isfinite(r)
        & (orig_id[iu[0]] != orig_id[iu[1]])
    )

    ok = valid.copy()

    # Excluir cuasi-duplicados semánticos, si corresponde
    if sigma_max is not None:
        ok &= s < sigma_max

    s, r = s[ok], r[ok]

    # --------------------------------------------------
    # 2. Métricas generales de asociación
    # --------------------------------------------------
    a = np.abs(r)

    out = {
        "assoc_n_pairs": int(s.size),
        "assoc_n_removed_sigma": int(valid.sum() - ok.sum()),
        "assoc_spearman_rho": (
            spearmanr(s, r)[0] if s.size >= 2 else np.nan
        ),
        "assoc_spearman_absrho": (
            spearmanr(s, a)[0] if s.size >= 2 else np.nan
        )
    }

    # --------------------------------------------------
    # 3. Seleccionar top semántico
    # --------------------------------------------------
    if s.size == 0:
        out["assoc_n_top1"] = 0

        for t in umbrales:
            out[f"assoc_n_strong_t{t}"] = 0
            out[f"assoc_n_negative_t{t}"] = 0
            out[f"assoc_prevalence_t{t}"] = np.nan
            out[f"assoc_precision_top1_t{t}"] = np.nan
            out[f"assoc_auc_t{t}"] = np.nan
            out[f"assoc_lift_t{t}"] = np.nan

        return out

    n_top = max(1, int(np.ceil(s.size * top)))
    idx_top = np.argpartition(s, -n_top)[-n_top:]

    out["assoc_n_top1"] = int(n_top)

    # --------------------------------------------------
    # 4. Métricas para cada umbral temporal
    # --------------------------------------------------
    for t in umbrales:

        # Etiqueta: relación temporal fuerte
        y = a >= t

        n_strong = int(y.sum())
        n_negative = int((~y).sum())

        prevalence = float(y.mean())
        precision_top1 = float(y[idx_top].mean())

        out[f"assoc_n_strong_t{t}"] = n_strong
        out[f"assoc_n_negative_t{t}"] = n_negative
        out[f"assoc_prevalence_t{t}"] = prevalence
        out[f"assoc_precision_top1_t{t}"] = precision_top1

        # AUC: requiere ambas clases
        if n_strong > 0 and n_negative > 0:
            out[f"assoc_auc_t{t}"] = roc_auc_score(y, s)
        else:
            out[f"assoc_auc_t{t}"] = np.nan

        # Lift: independiente de la calculabilidad del AUC
        out[f"assoc_lift_t{t}"] = (
            precision_top1 / prevalence
            if prevalence > 0
            else np.nan
        )

    return out


def permutar_identidades_temporales(M_tau, rng):
    """
    Permuta globalmente las identidades de los nodos temporales,
    conservando la estructura completa de la matriz de correlación.
    """
    n = M_tau.shape[0]
    permutation = rng.permutation(n)

    return M_tau[np.ix_(permutation, permutation)]


def calcular_pvalues_empiricos(metrics_observed, null_df):

    metrics_to_test = [
        key for key in metrics_observed
        if (
            key.startswith("assoc_spearman")
            or key.startswith("assoc_auc")
            or key.startswith("assoc_lift")
            or key.startswith("assoc_precision_top1")
        )
    ]

    pvalues = {}

    for metric in metrics_to_test:

        observed = metrics_observed[metric]
        null_values = null_df[metric].to_numpy()
        null_values = null_values[np.isfinite(null_values)]

        if not np.isfinite(observed) or len(null_values) == 0:
            pvalues[f"pvalue_{metric}"] = np.nan
            continue

        pvalue = (
            1 + np.sum(null_values >= observed)
        ) / (
            1 + len(null_values)
        )

        pvalues[f"pvalue_{metric}"] = float(pvalue)

    return pvalues


@hydra.main(
    config_path="configs",
    config_name="config",
    version_base=None
)
def run(cfg: DictConfig):

    sigma_max = OmegaConf.select(
        cfg,
        "sigma_max",
        default=None
    )

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(
        run_name=f"{cfg.experiment_name}_{cfg.DB}_smax{sigma_max}_permutation"
    ):

        # --------------------------------------------------
        # I/O operation
        # --------------------------------------------------
        df = pd.read_parquet(
            DATA_PATH / "processed" / f"{cfg.DB}_SERIES_EMB.parquet"
        )
        # END I/O operation

        # --------------------------------------------------
        # GROUPING
        # --------------------------------------------------
        if cfg.level != "ninguno":

            codes, resumen = grupos_por_nombre(
                df["indicador"],
                nivel=cfg.level
            )

            df["codes"] = codes
            df = seleccionar_variables_representativas(df)

            # print(resumen)

        # END GROUPING

        # --------------------------------------------------
        # Calculate original matrices
        # --------------------------------------------------
        M_tau = np.corrcoef(
            np.vstack(df.serie)
        )

        M_sigma = cosine_similarity(
            np.vstack(df.embedding)
        )

        orig_id = np.arange(len(df))

        # --------------------------------------------------
        # Observed metrics
        # --------------------------------------------------
        metrics_observed = asociacion_sigma_rho(
            M_sigma,
            M_tau,
            orig_id=orig_id,
            sigma_max=sigma_max
        )

        print("Métricas observadas:")
        print(metrics_observed)

        # --------------------------------------------------
        # Permutations
        # --------------------------------------------------
        null_results = []
        seed_permutation = range(
            *map(int, cfg.seed_permutation.strip("range()").split(","))
        )
        for b, seed in enumerate(seed_permutation):

            rng_permutation = np.random.default_rng(int(seed))

            M_tau_perm = permutar_identidades_temporales(
                M_tau,
                rng_permutation
            )

            metrics_null = asociacion_sigma_rho(
                M_sigma,
                M_tau_perm,
                orig_id=orig_id,
                sigma_max=sigma_max
            )

            metrics_null["permutation"] = b + 1
            metrics_null["seed_permutation"] = int(seed)

            null_results.append(metrics_null)

        # --------------------------------------------------
        # Null distribution
        # --------------------------------------------------
        null_df = pd.DataFrame(null_results)

        # --------------------------------------------------
        # Empirical p-values
        # --------------------------------------------------
        pvalues = calcular_pvalues_empiricos(
            metrics_observed,
            null_df
        )

        observed_df = pd.DataFrame([metrics_observed])
        pvalues_df = pd.DataFrame([pvalues])

        print("Valores p empíricos:")
        print(pvalues)

        # --------------------------------------------------
        # Save results
        # --------------------------------------------------
        null_df.to_csv(
            "null_permutations.csv",
            index=False
        )

        observed_df.to_csv(
            "observed_metrics.csv",
            index=False
        )

        pvalues_df.to_csv(
            "empirical_pvalues.csv",
            index=False
        )

        # --------------------------------------------------
        # MLflow logging
        # --------------------------------------------------
        mlflow.log_param("grouping", cfg.level)
        mlflow.log_param("dataset", cfg.DB)
        mlflow.log_param("sigma_max", sigma_max)
        mlflow.log_param(
            "n_permutations",
            len(cfg.seed_permutation)
        )

        mlflow.log_metrics(metrics_observed)

        mlflow.log_artifact("null_permutations.csv")
        mlflow.log_artifact("observed_metrics.csv")
        mlflow.log_artifact("empirical_pvalues.csv")


if __name__ == "__main__":
    run()
