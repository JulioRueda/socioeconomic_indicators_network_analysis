import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
import mlflow
import hydra

os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

from omegaconf import OmegaConf, DictConfig

from build_net import get_components_matrix, divide_net, consensus_communities
from normalizar_nombres import (
    grupos_por_nombre,
    seleccionar_variables_representativas,
)

DATA_PATH = Path.cwd() / "data"


def resumen_diccionario(d: dict) -> tuple[int, float]:
    """Cantidad de comunidades y tamaño promedio."""
    n_keys = len(d)
    if n_keys == 0:
        return 0, 0.0
    return n_keys, sum(len(v) for v in d.values()) / n_keys


def detectar_comunidades(G, nombre, strict=False):
    """
    Ejecuta el consenso de Leiden.

    Si strict=True, los errores y las redes sin aristas se propagan como
    excepciones. Esto se utiliza para positive_B porque una ejecución sin
    partición haría inválido el resultado principal B.
    """
    if G.number_of_edges() == 0:
        mlflow.set_tag(f"{nombre}_communities", "sin aristas")
        if strict:
            raise ValueError(
                f"{nombre}: la red no contiene aristas; "
                "no es posible detectar comunidades."
            )
        return None, None

    try:
        result = consensus_communities(G)
        if strict and (
            result is None
            or len(result) != 2
            or result[0] is None
            or len(result[0]) == 0
        ):
            raise RuntimeError(
                f"{nombre}: el procedimiento de consenso no devolvió "
                "una partición válida."
            )
        return result
    except Exception as e:
        mlflow.set_tag(f"{nombre}_communities", f"error: {e}")
        if strict:
            raise
        return None, None


def log_comunidades(comms, report, nombre, pref):
    """Registra las métricas de comunidades; no hace nada si no hubo partición."""
    if comms is None:
        return

    n, prom = resumen_diccionario(comms)
    mlflow.log_metric(f"{nombre}_n_communities", n)
    mlflow.log_metric(f"{nombre}_average_com_size", prom)

    for k, v in report.items():
        mlflow.log_metric(f"{pref}_{k}", v)



def etiquetas(comms):
    """{posición del indicador en df: id de comunidad}"""
    if comms is None:
        return None

    return {
        int(n): int(c)
        for c, nodes in comms.items()
        for n in nodes
    }


def guardar_matriz_grafo(G, path, n_nodes):
    """Guarda la matriz de adyacencia conservando el orden original de los nodos."""
    A = nx.to_scipy_sparse_array(
        G,
        nodelist=list(range(n_nodes)),
        format="csr",
    )
    sp.save_npz(path, A)


def construir_red_positiva_equivalente(M, delta):
    """
    Construye una red positiva seleccionando exactamente K aristas.

    K se define respecto del número total de pares posibles:
        K = round(delta * n_pairs)

    Solo se consideran pesos estrictamente positivos. Se seleccionan
    los K pesos positivos más altos, sin modificar sus valores.
    """
    n_nodes = M.shape[0]
    iu = np.triu_indices(n_nodes, k=1)

    scores = M[iu]
    assert np.isfinite(scores).all(), "M contiene NaN/inf"

    positive = scores > 0
    positive_scores = scores[positive]

    n_pairs = len(scores)
    K = int(round(n_pairs * delta))

    if K < 1:
        raise ValueError(
            f"DELTA={delta} produce K={K} aristas. "
            "Aumenta DELTA para construir la red positiva."
        )

    if K > len(positive_scores):
        raise ValueError(
            f"No es posible mantener la densidad solicitada: "
            f"DELTA={delta} requiere K={K} aristas positivas, "
            f"pero la matriz solo contiene {len(positive_scores)} "
            "pesos estrictamente positivos. "
            "Debes reducir DELTA o revisar los datos."
        )

    positive_i = iu[0][positive]
    positive_j = iu[1][positive]

    # Selección de los K pesos positivos más altos.
    top = np.argpartition(positive_scores, -K)[-K:]

    keep = np.zeros(M.shape, dtype=bool)
    keep[positive_i[top], positive_j[top]] = True
    keep |= keep.T

    M_pos = np.where(keep, M, 0.0)

    return M_pos, K, float(positive_scores[top].min())




@hydra.main(config_path="configs", config_name="config", version_base=None)
def run(cfg: DictConfig):

    use_abs = OmegaConf.select(cfg, "use_abs", default=True)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg.experiment_name)

    run_name = (
        f"{cfg.experiment_name}_{cfg.DB}_{cfg.level}_"
        f"beta{cfg.BETA}_delta{cfg.DELTA}"
    )

    with mlflow.start_run(run_name=run_name), tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # ---------------------------------------------------------
        # 1. CARGA Y PREPROCESAMIENTO
        # ---------------------------------------------------------

        df = pd.read_parquet(
            DATA_PATH / "processed" / f"{cfg.DB}_SERIES_EMB.parquet"
        )

        if cfg.level != "ninguno":
            codes, resumen = grupos_por_nombre(
                df["indicador"],
                nivel=cfg.level,
            )
            df["codes"] = codes
            df = seleccionar_variables_representativas(df)
            print(resumen)

        mlflow.log_param("grouping", cfg.level)

        # El orden de filas de df define la posición de cada nodo.
        names = df["indicador"].tolist()

        # ---------------------------------------------------------
        # 2. CONSTRUCCIÓN DE LAS MATRICES
        # ---------------------------------------------------------

        M_tau = np.corrcoef(np.vstack(df.serie))
        M_sigma = cosine_similarity(np.vstack(df.embedding))

        M = (1 - cfg.BETA) * M_sigma + cfg.BETA * M_tau

        N_nodes = M.shape[0]
        iu = np.triu_indices(N_nodes, k=1)

        # ---------------------------------------------------------
        # 3. RED FIRMADA ORIGINAL
        # ---------------------------------------------------------

        # Se conserva el procedimiento original de selección.
        score = np.abs(M[iu]) if use_abs else M[iu]

        assert np.isfinite(score).all(), "M contiene NaN/inf"

        K_signed = int(round(len(score) * cfg.DELTA))

        keep_signed = np.zeros(M.shape, dtype=bool)

        if K_signed > 0:
            top_signed = np.argpartition(
                score,
                -K_signed,
            )[-K_signed:]

            keep_signed[iu[0][top_signed], iu[1][top_signed]] = True
            keep_signed |= keep_signed.T

            mlflow.log_metric(
                "abs_tol_effective",
                float(score[top_signed].min()),
            )

        M_signed = np.where(keep_signed, M, 0.0)

        mlflow.log_metric("target_edges_signed", K_signed)

        # Construcción de la red firmada.
        G, metricas, componentes, tamanhos = get_components_matrix(
            matriz_adyacencia=M_signed,
            threshold=0.0,
        )

        Gc = G.subgraph(componentes[0]).copy()

        # Separación de las aristas positivas y negativas de la red firmada.
        G_pos, G_neg = divide_net(Gc)

        # ---------------------------------------------------------
        # 4. RED POSITIVA A DENSIDAD EQUIVALENTE (RESULTADO B)
        # ---------------------------------------------------------

        # Importante: se construye directamente desde M, antes de aplicar
        # el filtrado firmado. Solo se consideran pesos estrictamente > 0.
        M_pos_B, K_pos_B, min_positive_weight = (
            construir_red_positiva_equivalente(
                M,
                cfg.DELTA,
            )
        )

        G_B, metricas_B, componentes_B, tamanhos_B = get_components_matrix(
            matriz_adyacencia=M_pos_B,
            threshold=0.0,
        )

        # Componente gigante de la red positiva equivalente.
        Gc_B = G_B.subgraph(componentes_B[0]).copy()

        # Detección de comunidades para el resultado B.
        pos_communities_B, pos_report_B = detectar_comunidades(
            Gc_B,
            "positive_B",
            strict=True,
        )

        # ---------------------------------------------------------
        # 5. COMUNIDADES DE LA RED FIRMADA ORIGINAL
        # ---------------------------------------------------------

        # Se mantienen para no perder el análisis previo de la red firmada.
        pos_communities, pos_report = detectar_comunidades(
            G_pos,
            "positive_signed",
        )

        neg_communities, neg_report = detectar_comunidades(
            G_neg,
            "negative",
        )

        # ---------------------------------------------------------
        # 6. GUARDADO DE MATRICES
        # ---------------------------------------------------------

        tag = (
            f"{cfg.DB}_{cfg.level}_"
            f"beta{cfg.BETA}_delta{cfg.DELTA}"
        )

        # Red positiva equivalente: este será el artefacto que debe
        # utilizar compare_partitions.py para comparar las redes positivas.
        npz_path_B = tmp / f"G_{tag}.npz"
        guardar_matriz_grafo(G_B, npz_path_B, N_nodes)
        mlflow.log_artifact(str(npz_path_B))

        # Red firmada original: se conserva en un archivo separado.
        npz_path_signed = tmp / f"signed_network_{tag}.npz"
        guardar_matriz_grafo(G, npz_path_signed, N_nodes)
        mlflow.log_artifact(str(npz_path_signed))

        # ---------------------------------------------------------
        # 7. GUARDADO DE PARTICIONES
        # ---------------------------------------------------------

        payload = {
            # Posición -> nombre del indicador.
            "names": names,

            # Partición positiva del resultado B:
            # red positiva con densidad equivalente.
            "pos_labels": etiquetas(pos_communities_B),

            # Se conserva también la partición positiva de la red firmada.
            "pos_labels_signed": etiquetas(pos_communities),

            # Partición negativa de la red firmada.
            "neg_labels": etiquetas(neg_communities),

            "beta": cfg.BETA,
            "delta": cfg.DELTA,
            "level": cfg.level,
            "dataset": cfg.DB,
            "rank_by": "abs" if use_abs else "signed",

            "n_nodes": N_nodes,

            # K de la red firmada original.
            "target_edges_signed": K_signed,

            # K de la red positiva equivalente.
            "target_edges": K_pos_B,

            "giant_size": Gc.number_of_nodes(),
            "giant_size_positive_B": Gc_B.number_of_nodes(),

            "positive_B_min_weight": min_positive_weight,
            "positive_B_density_target": cfg.DELTA,
        }

        part_path = tmp / f"partition_{tag}.json"
        part_path.write_text(
            json.dumps(payload, ensure_ascii=False)
        )
        mlflow.log_artifact(str(part_path))

        # ---------------------------------------------------------
        # 8. LOGS
        # ---------------------------------------------------------

        mlflow.log_param("dataset", cfg.DB)
        mlflow.log_param("beta", cfg.BETA)
        mlflow.log_param("delta", cfg.DELTA)
        mlflow.log_param(
            "rank_by",
            "abs" if use_abs else "signed",
        )

        mlflow.log_metric("target_edges_signed", K_signed)
        mlflow.log_metric("target_edges_positive_B", K_pos_B)

        for key, value in metricas.items():
            mlflow.log_metric(f"general_{key}", value)

        for key, value in metricas_B.items():
            mlflow.log_metric(f"positive_B_general_{key}", value)

        # Métricas de las redes originales.
        for nombre, g in (
            ("giantComponent", Gc),
            ("Positive", G_pos),
            ("Negative", G_neg),
        ):
            mlflow.log_metric(
                f"{nombre}_nodos",
                g.number_of_nodes(),
            )
            mlflow.log_metric(
                f"{nombre}_aristas",
                g.number_of_edges(),
            )
            mlflow.log_metric(
                f"{nombre}_densidad",
                nx.density(g),
            )

        # Métricas de la red positiva equivalente.
        mlflow.log_metric(
            "Positive_B_nodos",
            Gc_B.number_of_nodes(),
        )
        mlflow.log_metric(
            "Positive_B_aristas",
            Gc_B.number_of_edges(),
        )
        mlflow.log_metric(
            "Positive_B_densidad",
            nx.density(Gc_B),
        )

        log_comunidades(
            pos_communities_B,
            pos_report_B,
            "positive_B",
            "pos_B",
        )

        log_comunidades(
            pos_communities,
            pos_report,
            "positive_signed",
            "pos_signed",
        )

        log_comunidades(
            neg_communities,
            neg_report,
            "negative",
            "neg",
        )


if __name__ == "__main__":
    run()