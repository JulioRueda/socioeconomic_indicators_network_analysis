import pandas as pd 
import numpy as np 
from pathlib import Path
DATA_PATH = Path.cwd()/ "data"
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr
import mlflow
import hydra
import os 
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from omegaconf import DictConfig, OmegaConf
from normalizar_nombres import grupos_por_nombre, fuente_desde_nombre, seleccionar_variables_representativas





def asociacion_sigma_rho(
    M_sigma,
    M_tau,
    orig_id,
    sigma_max=None,
    umbrales=(0.5, 0.7, 0.8, 0.9, 0.95),
    tops=(0.01, 0.05)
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

    if any(not 0 < p <= 1 for p in tops):
        raise ValueError("Cada valor de tops debe estar en el intervalo (0, 1].")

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
        for p in tops:
            out[f"assoc_n_top{p*100:g}"] = 0

        for t in umbrales:
            out[f"assoc_n_strong_t{t}"] = 0
            out[f"assoc_n_negative_t{t}"] = 0
            out[f"assoc_prevalence_t{t}"] = np.nan
            for p in tops:
                out[f"assoc_precision_top{p*100:g}_t{t}"] = np.nan
                out[f"assoc_recall_top{p*100:g}_t{t}"] = np.nan
            out[f"assoc_pr_auc_t{t}"] = np.nan
            out[f"assoc_auc_t{t}"] = np.nan
            out[f"assoc_lift_t{t}"] = np.nan

        return out

    idx_tops = {}
    for p in tops:
        k = f"{p*100:g}"   # 0.01 -> "1", 0.05 -> "5"
        n_top = max(1, int(np.ceil(s.size * p)))
        idx_tops[k] = (n_top, np.argpartition(s, -n_top)[-n_top:])
        out[f"assoc_n_top{k}"] = int(n_top)

    # --------------------------------------------------
    # 4. Métricas para cada umbral temporal
    # --------------------------------------------------
    for t in umbrales:

        # Etiqueta: relación temporal fuerte
        y = a >= t

        n_strong = int(y.sum())
        n_negative = int((~y).sum())

        prevalence = float(y.mean())

        out[f"assoc_n_strong_t{t}"] = n_strong
        out[f"assoc_n_negative_t{t}"] = n_negative
        out[f"assoc_prevalence_t{t}"] = prevalence

        # Precisión y exhaustividad (recall) en cada top
        for k, (n_top, idx_top) in idx_tops.items():
            tp = int(y[idx_top].sum())
            out[f"assoc_precision_top{k}_t{t}"] = tp / n_top
            out[f"assoc_recall_top{k}_t{t}"] = (
                tp / n_strong if n_strong > 0 else np.nan
            )

        # Lift original (se calcula con el primer top de la lista, 1 % por defecto)
        precision_top1 = out[f"assoc_precision_top{next(iter(idx_tops))}_t{t}"]

        # AUC: requiere ambas clases
        if n_strong > 0 and n_negative > 0:
            out[f"assoc_auc_t{t}"] = roc_auc_score(y, s)
        else:
            out[f"assoc_auc_t{t}"] = np.nan

        # PR-AUC                                  
        out[f"assoc_pr_auc_t{t}"] = (
            average_precision_score(y, s) if n_strong > 0 else np.nan
        )

        # Lift: independiente de la calculabilidad del AUC
        out[f"assoc_lift_t{t}"] = (
            precision_top1 / prevalence
            if prevalence > 0
            else np.nan
        )

    return out



@hydra.main(config_path='configs', config_name='config', version_base=None)
def run(cfg: DictConfig):
    sigma_max = OmegaConf.select(cfg, "sigma_max", default=None)   # None = sin corte
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg.experiment_name)
    with mlflow.start_run(run_name=f"{cfg.experiment_name}_{cfg.DB}_smax{sigma_max}_seed{cfg.seed}"):

        #I/O operation
        df = pd.read_parquet(DATA_PATH / "processed" / f"{cfg.DB}_SERIES_EMB.parquet")
        #END I/O operation
        
        # GROUPING
        if cfg.level != "ninguno":
            codes, resumen = grupos_por_nombre(df["indicador"], nivel=cfg.level)
            df["codes"] = codes
            df = seleccionar_variables_representativas(df)
            #print(resumen)
        # END GROUPING

        # Remuestreo de nodos con reemplazo (antes de calcular las matrices)
        if cfg.get("bootstrap", True):
            rng = np.random.default_rng(cfg.seed)
            idx = rng.integers(0, len(df), size=len(df))
        else:
            idx = np.arange(len(df))   # estimación puntual
        df_b = df.iloc[idx]
        #Calculate matrices
        if cfg.time_correlation == "pearson":
            M_tau = np.corrcoef(np.vstack(df_b.serie))
        elif cfg.time_correlation == "spearman":
            datos = np.vstack(df_b['serie'].values)
            # y devuelve una tupla (matriz_correlacion, p_valores)
            M_tau, _ = spearmanr(datos, axis=1)
        M_sigma = cosine_similarity(np.vstack(df_b.embedding))

        metrics = asociacion_sigma_rho(M_sigma, M_tau, orig_id=idx, sigma_max=sigma_max)
        metrics["assoc_n_unique_nodes"] = len(np.unique(idx))   # esperado: ~63% de N
        mlflow.log_param("time_cor", cfg.time_correlation)
        mlflow.log_param("grouping", cfg.level)
        mlflow.log_param("seed", cfg.seed)
        mlflow.log_param("dataset", cfg.DB)
        mlflow.log_param("sigma_max", sigma_max)
        mlflow.log_metrics(metrics)


if __name__ == "__main__":
    run()
