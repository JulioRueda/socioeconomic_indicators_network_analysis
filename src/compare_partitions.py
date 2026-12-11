
"""
Resultado B: compara las redes del barrido (beta x delta x level x DB)
a densidad igualada.

Además de las comparaciones entre particiones, genera:
    - network_summary.csv: estructura, componentes, cobertura y estabilidad Leiden.
    - community_membership.csv: indicador y comunidad asignada.
    - community_profiles.csv: tamaño y ejemplos de indicadores por comunidad.
    - partition_comparison.csv: NMI, ARI, VI, Jaccard y referencias nulas.

Lee de MLflow los artefactos que guarda main_resultB.py:
    - partition_*.json
    - G_*.npz

Para cada grupo (dataset, level, delta, rank_by), compara todas las parejas
de beta y, adicionalmente, todas las particiones sobre la intersección común
de nodos compartida por todos los betas del grupo.

Comparaciones por pareja:
  - Particiones sobre nodos comunes:
        NMI, ARI, VI y VI normalizada.
  - Piso: NMI con etiquetas permutadas.
  - Aristas: Jaccard entre conjuntos de aristas.
  - Referencia uniforme: Jaccard esperado bajo selección independiente
    y uniforme de aristas con igual número de aristas.
  - Techo: ARI medio entre la partición guardada y la de sub-redes
    con una fracción de los nodos (una corrida de Leiden por réplica).

Comparaciones sobre la intersección común de todos los betas:
  - NMI, ARI, VI y VI normalizada.
  - Piso: NMI con etiquetas permutadas.

Validaciones:
  - Los nombres de indicadores deben coincidir exactamente entre betas
    dentro de cada grupo, tanto en contenido como en orden.
  - Los índices de las particiones deben estar dentro del universo de nodos.
  - La matriz de adyacencia debe tener dimensiones compatibles con names.

Uso:
    python compare_partitions.py --experiment Result_B_v0_intento3
"""

import argparse
import json
import os
import tempfile
from itertools import combinations
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import igraph as ig
import leidenalg as la
import mlflow
import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlflow.tracking import MlflowClient
from scipy.stats import entropy
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    adjusted_rand_score,
    mutual_info_score,
    normalized_mutual_info_score,
)


# Betas que deben estar presentes en cada grupo (dataset, level, delta, rank_by).
# Se pueden sobrescribir desde la línea de comandos con --expected-betas.
DEFAULT_EXPECTED_BETAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


# ----------------------------------------------------------------------------
# Lectura de MLflow
# ----------------------------------------------------------------------------
def cargar_redes(experiment, tmp):
    """
    Devuelve:
        {
            (dataset, level, delta, rank_by, beta):
                {
                    labels,
                    names,
                    run_id,
                    npz
                }
        }

    Si hay runs repetidos para una misma configuración, gana el más reciente.
    """
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)

    if exp is None:
        raise SystemExit(
            f"No existe el experimento {experiment!r}. "
            "Revisa --experiment y --tracking-uri."
        )

    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        max_results=50000,
    )

    redes = {}

    for r in runs:
        rid = r.info.run_id

        files = [f.path for f in client.list_artifacts(rid)]

        partitions = sorted(
            f for f in files
            if f.startswith("partition_") and f.endswith(".json")
        )
        matrices = sorted(
            f for f in files
            if f.startswith("G_") and f.endswith(".npz")
        )

        # Este experimento debe contener exclusivamente ejecuciones del
        # barrido B; una ejecución FINISHED sin ambos artefactos es un error.
        if len(partitions) != 1 or len(matrices) != 1:
            raise ValueError(
                f"Run {rid}: se esperaba exactamente un artefacto "
                f"partition_*.json y un G_*.npz; encontrados "
                f"{len(partitions)} y {len(matrices)}, respectivamente. "
                f"Artefactos raíz: {files}"
            )

        part = partitions[0]
        npz = matrices[0]

        P = json.loads(
            Path(
                mlflow.artifacts.download_artifacts(
                    run_id=rid,
                    artifact_path=part,
                    dst_path=str(tmp / rid),
                )
            ).read_text()
        )

        labels = P.get("pos_labels")

        if not isinstance(labels, dict) or len(labels) == 0:
            raise ValueError(
                f"Run {rid}: 'pos_labels' está ausente o vacío en {part}. "
                "La ejecución no contiene una partición válida del "
                "resultado B; no se omitirá silenciosamente."
            )

        names = P.get("names")

        if names is None:
            raise ValueError(
                f"El run {rid} no contiene 'names' en {part}. "
                "No es posible validar el universo y orden de los nodos."
            )

        names = list(names)

        if len(names) != len(set(names)):
            raise ValueError(
                f"El run {rid} contiene nombres de indicadores duplicados."
            )

        labels = {int(k): int(v) for k, v in labels.items()}

        if any(i < 0 or i >= len(names) for i in labels):
            raise ValueError(
                f"El run {rid} contiene índices de nodos fuera del rango "
                f"válido [0, {len(names) - 1}]."
            )

        required_fields = ("dataset", "level", "delta", "rank_by", "beta")
        missing_fields = [field for field in required_fields if field not in P]
        if missing_fields:
            raise ValueError(
                f"Run {rid}: faltan campos obligatorios en {part}: "
                f"{missing_fields}"
            )

        key = (
            P["dataset"],
            P["level"],
            float(P["delta"]),
            P["rank_by"],
            round(float(P["beta"]), 3),
        )

        if key in redes:
            # Los runs se recorren por start_time ASC: conserva el más reciente,
            # pero deja constancia explícita de que hay una repetición.
            print(
                f"Advertencia: configuración duplicada {key}; "
                f"se reemplaza el run {redes[key]['run_id']} por {rid}."
            )

        redes[key] = dict(
            labels=labels,
            names=names,
            run_id=rid,
            npz=npz,
            dataset=P["dataset"],
            level=P["level"],
            delta=float(P["delta"]),
            rank_by=P["rank_by"],
            beta=round(float(P["beta"]), 3),
        )

    return redes


def validar_universo_nodos(redes, grupo):
    """
    Comprueba que todos los betas de un mismo grupo tengan exactamente
    los mismos nombres de indicadores y en el mismo orden.
    """
    keys = sorted(
        [k for k in redes if k[:4] == grupo],
        key=lambda k: k[-1],
    )

    if not keys:
        return

    key_ref = keys[0]
    names_ref = redes[key_ref]["names"]

    for key in keys[1:]:
        names = redes[key]["names"]

        if names != names_ref:
            if len(names) != len(names_ref):
                detalle = (
                    f"distinto número de indicadores "
                    f"({len(names)} frente a {len(names_ref)})"
                )
            else:
                idx = next(
                    i
                    for i, (a, b) in enumerate(zip(names_ref, names))
                    if a != b
                )
                detalle = (
                    f"primer desacuerdo en la posición {idx}: "
                    f"{names_ref[idx]!r} frente a {names[idx]!r}"
                )

            raise ValueError(
                "\nUniverso de nodos incompatible.\n"
                f"Grupo: {grupo}\n"
                f"Beta de referencia: {key_ref[-1]}\n"
                f"Beta incompatible: {key[-1]}\n"
                f"Detalle: {detalle}\n"
                "No se pueden comparar índices de nodos de redes "
                "con universos u órdenes diferentes."
            )

        n_nodes = len(names)

        if any(i >= n_nodes for i in redes[key]["labels"]):
            raise ValueError(
                f"El run {redes[key]['run_id']} contiene etiquetas "
                "para índices fuera del universo de nodos."
            )


def validar_betas_esperados(redes, grupo, betas_esperados):
    """
    Exige que cada grupo tenga exactamente el conjunto de betas configurado.
    Evita producir comparaciones aparentemente completas con un barrido parcial.
    """
    obtenidos = {
        round(float(k[-1]), 3)
        for k in redes
        if k[:4] == grupo
    }
    esperados = {round(float(b), 3) for b in betas_esperados}

    if obtenidos != esperados:
        raise ValueError(
            "\\nBarrido de beta incompleto o inesperado.\\n"
            f"Grupo: {grupo}\\n"
            f"Betas esperados: {sorted(esperados)}\\n"
            f"Betas obtenidos: {sorted(obtenidos)}\\n"
            f"Faltantes: {sorted(esperados - obtenidos)}\\n"
            f"No esperados: {sorted(obtenidos - esperados)}"
        )


def cargar_adyacencia(red, tmp):
    f = mlflow.artifacts.download_artifacts(
        run_id=red["run_id"],
        artifact_path=red["npz"],
        dst_path=str(tmp / red["run_id"]),
    )

    A = sp.load_npz(f).tocsr()

    n = len(red["names"])

    if A.shape != (n, n):
        raise ValueError(
            f"Dimensiones incompatibles en el run {red['run_id']}: "
            f"matriz {A.shape}, pero names contiene {n} indicadores."
        )

    return A


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def metricas_particion(xa, xb):
    """
    Métricas de similitud entre dos particiones.

    VI = H(X) + H(Y) - 2 I(X,Y)
    VI normalizada = VI / log(n)

    Para n <= 1, la VI normalizada se devuelve como NaN.
    """
    xa = np.asarray(xa)
    xb = np.asarray(xb)

    if len(xa) != len(xb):
        raise ValueError("Las particiones deben tener igual longitud.")

    n = len(xa)

    if n == 0:
        return {
            "nmi": np.nan,
            "ari": np.nan,
            "vi": np.nan,
            "vi_norm": np.nan,
        }

    xa = np.unique(xa, return_inverse=True)[1]
    xb = np.unique(xb, return_inverse=True)[1]

    vi = (
        entropy(np.bincount(xa))
        + entropy(np.bincount(xb))
        - 2 * mutual_info_score(xa, xb)
    )

    vi_norm = vi / np.log(n) if n > 1 else np.nan

    return {
        "nmi": normalized_mutual_info_score(xa, xb),
        "ari": adjusted_rand_score(xa, xb),
        "vi": float(vi),
        "vi_norm": float(vi_norm),
    }


def metricas_nulo_nmi(xa, xb, n_perm, rng):
    """
    Distribución nula de NMI mediante permutación de las etiquetas
    de la segunda partición.
    """
    if n_perm <= 0:
        return {}

    nulo = [
        normalized_mutual_info_score(xa, rng.permutation(xb))
        for _ in range(n_perm)
    ]

    return {
        "nmi_null_mean": float(np.mean(nulo)),
        "nmi_null_p95": float(np.percentile(nulo, 95)),
    }


def jaccard_aristas(Ea, Eb):
    """
    Jaccard entre dos matrices binarias de aristas no dirigidas.
    """
    inter = Ea.multiply(Eb).nnz
    union = Ea.nnz + Eb.nnz - inter

    return inter / union if union > 0 else np.nan


def jaccard_null_uniform(delta):
    """
    Jaccard esperado bajo selección independiente y uniforme de dos
    conjuntos de aristas de igual tamaño, respecto al mismo universo.

    Es una referencia teórica uniforme, no la esperanza exacta del
    procedimiento de selección top-K ponderado.
    """
    if not 0 < delta <= 1:
        return np.nan

    return delta / (2 - delta)


# ----------------------------------------------------------------------------
# Techo por submuestreo
# ----------------------------------------------------------------------------
def ari_submuestreo(A, labels, n_rep, frac, rng):
    """
    ARI medio entre la partición guardada y las particiones obtenidas
    mediante subredes inducidas por una muestra de frac de los nodos.

    Se ejecuta una sola corrida de Leiden por réplica.
    """
    if n_rep <= 0:
        return np.nan

    if not 0 < frac <= 1:
        raise ValueError("--subsampling-frac debe estar en el intervalo (0, 1].")

    nodos = np.array(sorted(labels))

    if len(nodos) < 2:
        return np.nan

    Apos = sp.triu(A.multiply(A > 0), k=1).tocsr()
    Apos = Apos[nodos][:, nodos]

    base = np.array([labels[i] for i in nodos])

    n_sample = int(frac * len(nodos))

    if n_sample < 2:
        return np.nan

    out = []

    for _ in range(n_rep):
        s = np.sort(
            rng.choice(len(nodos), n_sample, replace=False)
        )

        sub = Apos[s][:, s].tocoo()

        edges = list(zip(sub.row.tolist(), sub.col.tolist()))

        g = ig.Graph(
            n=len(s),
            edges=edges,
            directed=False,
        )

        if len(sub.data):
            g.es["weight"] = sub.data.tolist()
        else:
            g.es["weight"] = []

        if g.ecount() == 0:
            continue

        part = la.find_partition(
            g,
            la.ModularityVertexPartition,
            weights="weight",
            n_iterations=-1,
            seed=int(rng.integers(1_000_000_000)),
        )

        out.append(
            adjusted_rand_score(base[s], part.membership)
        )

    return float(np.mean(out)) if out else np.nan


# ----------------------------------------------------------------------------
# Comparación por parejas
# ----------------------------------------------------------------------------
def comparar_pareja(
    g,
    ba,
    bb,
    redes,
    aristas,
    techo,
    args,
    rng,
):
    ka, kb = g + (ba,), g + (bb,)

    la_, lb_ = redes[ka]["labels"], redes[kb]["labels"]

    comunes = sorted(set(la_) & set(lb_))

    fila = dict(
        dataset=g[0],
        level=g[1],
        delta=g[2],
        rank_by=g[3],
        beta_a=ba,
        beta_b=bb,
        n_a=len(la_),
        n_b=len(lb_),
        n_common=len(comunes),
        frac_common=(
            len(comunes) / min(len(la_), len(lb_))
            if min(len(la_), len(lb_)) > 0
            else np.nan
        ),
    )

    if len(comunes) >= 2:
        xa = np.array([la_[i] for i in comunes])
        xb = np.array([lb_[i] for i in comunes])

        fila.update(
            k_a=len(np.unique(xa)),
            k_b=len(np.unique(xb)),
            **metricas_particion(xa, xb),
        )

        fila.update(
            metricas_nulo_nmi(xa, xb, args.n_perm, rng)
        )
    else:
        fila.update(
            k_a=np.nan,
            k_b=np.nan,
            nmi=np.nan,
            ari=np.nan,
            vi=np.nan,
            vi_norm=np.nan,
        )

    fila["jaccard"] = jaccard_aristas(
        aristas(ka),
        aristas(kb),
    )

    fila["jaccard_null_uniform"] = jaccard_null_uniform(g[2])

    expected = fila["jaccard_null_uniform"]

    fila["jaccard_ratio_uniform"] = (
        fila["jaccard"] / expected
        if pd.notna(fila["jaccard"]) and pd.notna(expected) and expected > 0
        else np.nan
    )

    fila["subsample_ari_a"] = techo(ka)
    fila["subsample_ari_b"] = techo(kb)

    return fila


# ----------------------------------------------------------------------------
# Comparación sobre la intersección de todos los betas
# ----------------------------------------------------------------------------
def comparar_interseccion_total(g, betas, redes, args, rng):
    """
    Calcula métricas entre todas las parejas de beta usando el mismo
    conjunto de nodos: la intersección compartida por todos los betas.
    """
    keys = [g + (b,) for b in betas]

    comunes = set(redes[keys[0]]["labels"])

    for key in keys[1:]:
        comunes &= set(redes[key]["labels"])

    comunes = sorted(comunes)

    filas = []

    for ba, bb in combinations(betas, 2):
        ka, kb = g + (ba,), g + (bb,)

        fila = dict(
            dataset=g[0],
            level=g[1],
            delta=g[2],
            rank_by=g[3],
            beta_a=ba,
            beta_b=bb,
            n_common_all=len(comunes),
            frac_common_all=(
                len(comunes) / len(redes[ka]["labels"])
                if len(redes[ka]["labels"]) > 0
                else np.nan
            ),
        )

        if len(comunes) >= 2:
            xa = np.array(
                [redes[ka]["labels"][i] for i in comunes]
            )

            xb = np.array(
                [redes[kb]["labels"][i] for i in comunes]
            )

            metricas = metricas_particion(xa, xb)

            fila.update({
                f"{m}_all": v
                for m, v in metricas.items()
            })

            nulo = metricas_nulo_nmi(
                xa,
                xb,
                args.n_perm,
                rng,
            )

            fila.update({
                f"{m}_all": v
                for m, v in nulo.items()
            })

        else:
            fila.update(
                nmi_all=np.nan,
                ari_all=np.nan,
                vi_all=np.nan,
                vi_norm_all=np.nan,
                nmi_null_mean_all=np.nan,
                nmi_null_p95_all=np.nan,
            )

        filas.append(fila)

    return filas, len(comunes)



# ----------------------------------------------------------------------------
# Resumen estructural y descriptivo de cada red
# ----------------------------------------------------------------------------
def resumir_red(red, A, n_leiden_repeats, seed):
    """Calcula métricas estructurales sobre la red completa y comunidades guardadas."""
    A = A.tocsr()
    n = A.shape[0]
    # La red B debe ser no dirigida; se usa la parte no nula de la matriz.
    A_bin = A.copy()
    A_bin.data = (A_bin.data != 0).astype(np.int8)
    A_bin.eliminate_zeros()
    A_bin = sp.triu(A_bin, k=1).tocsr()
    n_edges = int(A_bin.nnz)
    n_possible = n * (n - 1) // 2
    density = n_edges / n_possible if n_possible else np.nan
    n_comp, component_labels = connected_components(
        A_bin + A_bin.T, directed=False, return_labels=True
    )
    comp_sizes = np.bincount(component_labels) if n else np.array([], dtype=int)
    comp_sizes = np.sort(comp_sizes)[::-1]
    giant_size = int(comp_sizes[0]) if len(comp_sizes) else 0
    labels = red["labels"]
    n_labeled = len(labels)
    communities = {}
    for node, comm in labels.items():
        communities.setdefault(int(comm), []).append(int(node))
    comm_sizes = sorted((len(v) for v in communities.values()), reverse=True)
    n_communities = len(comm_sizes)
    gc_coverage = giant_size / n if n else np.nan
    label_coverage = n_labeled / n if n else np.nan

    # Modularidad de la partición almacenada sobre los nodos etiquetados.
    modularity = np.nan
    if n_labeled >= 2 and n_communities >= 2:
        nodes = sorted(labels)
        sub = A[nodes][:, nodes].tocsr()
        coo = sp.triu(sub, k=1).tocoo()
        graph = ig.Graph(n=len(nodes), edges=list(zip(coo.row, coo.col)), directed=False)
        graph.es["weight"] = coo.data.tolist()
        membership_map = {c: j for j, c in enumerate(sorted(set(labels.values())))}
        membership = [membership_map[labels[i]] for i in nodes]
        if graph.ecount():
            modularity = float(graph.modularity(membership, weights="weight"))

    # Robustez algorítmica: repetir Leiden en la misma red inducida por nodos etiquetados.
    leiden_ari = []
    leiden_n_communities = []
    if n_leiden_repeats > 0 and n_labeled >= 2:
        nodes = sorted(labels)
        sub = A[nodes][:, nodes].tocsr()
        coo = sp.triu(sub, k=1).tocoo()
        graph = ig.Graph(n=len(nodes), edges=list(zip(coo.row, coo.col)), directed=False)
        graph.es["weight"] = coo.data.tolist()
        if graph.ecount():
            reference = np.array([labels[i] for i in nodes])
            rng = np.random.default_rng(seed)
            for _ in range(n_leiden_repeats):
                part = la.find_partition(
                    graph, la.ModularityVertexPartition, weights="weight",
                    n_iterations=-1, seed=int(rng.integers(1_000_000_000))
                )
                leiden_ari.append(float(adjusted_rand_score(reference, part.membership)))
                leiden_n_communities.append(len(set(part.membership)))

    row = {
        "dataset": red["dataset"], "level": red["level"],
        "delta": red["delta"], "rank_by": red["rank_by"],
        "beta": red["beta"], "run_id": red["run_id"],
        "n_nodes": n, "n_possible_edges": n_possible,
        "n_edges": n_edges, "density_observed": density,
        "mean_degree": 2 * n_edges / n if n else np.nan,
        "n_components": int(n_comp),
        "giant_component_size": giant_size,
        "giant_component_fraction": gc_coverage,
        "second_component_size": int(comp_sizes[1]) if len(comp_sizes) > 1 else 0,
        "n_labeled_nodes": n_labeled,
        "label_coverage": label_coverage,
        "n_communities": n_communities,
        "largest_community_size": comm_sizes[0] if comm_sizes else 0,
        "median_community_size": float(np.median(comm_sizes)) if comm_sizes else np.nan,
        "smallest_community_size": comm_sizes[-1] if comm_sizes else 0,
        "modularity_saved_partition": modularity,
        "leiden_repeat_ari_mean": float(np.mean(leiden_ari)) if leiden_ari else np.nan,
        "leiden_repeat_ari_sd": float(np.std(leiden_ari, ddof=1)) if len(leiden_ari) > 1 else np.nan,
        "leiden_repeat_ari_min": float(np.min(leiden_ari)) if leiden_ari else np.nan,
        "leiden_repeat_ari_max": float(np.max(leiden_ari)) if leiden_ari else np.nan,
        "leiden_repeat_n_communities_mean": float(np.mean(leiden_n_communities)) if leiden_n_communities else np.nan,
    }
    return row, communities


def exportar_comunidades(red, communities):
    """Filas por indicador y por comunidad para interpretación sustantiva."""
    membership_rows = []
    profile_rows = []
    names = red["names"]
    for comm, nodes in sorted(communities.items(), key=lambda x: (-len(x[1]), x[0])):
        ordered = sorted(nodes)
        profile_rows.append({
            "dataset": red["dataset"], "level": red["level"],
            "delta": red["delta"], "rank_by": red["rank_by"],
            "beta": red["beta"], "community": comm,
            "community_size": len(ordered),
            "indicator_examples": " | ".join(str(names[i]) for i in ordered[:15]),
        })
        for i in ordered:
            membership_rows.append({
                "dataset": red["dataset"], "level": red["level"],
                "delta": red["delta"], "rank_by": red["rank_by"],
                "beta": red["beta"], "node_index": i,
                "indicator": names[i], "community": comm,
                "community_size": len(ordered),
            })
    return membership_rows, profile_rows


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--experiment",
        required=True,
        help="experimento con los runs de main_resultB.py",
    )

    ap.add_argument(
        "--out-experiment",
        default="B_comparacion_particiones",
    )
    ap.add_argument(
        "--output-dir",
        default="resultados_B",
        help="directorio local donde guardar todos los CSV generados",
    )

    ap.add_argument(
        "--tracking-uri",
        default="file:./mlruns",
    )

    ap.add_argument(
        "--n-perm",
        type=int,
        default=1000,
        help="permutaciones para la referencia nula del NMI (0 = sin referencia)",
    )

    ap.add_argument(
        "--n-subsampling", "--n-ceiling",
        dest="n_subsampling",
        type=int,
        default=100,
        help="réplicas de ARI bajo submuestreo (0 = desactivado)",
    )

    ap.add_argument(
        "--n-leiden-repeats",
        type=int,
        default=20,
        help="repeticiones adicionales de Leiden por red para evaluar estabilidad",
    )

    ap.add_argument(
        "--subsampling-betas", "--ceiling-betas",
        dest="subsampling_betas",
        type=float,
        nargs="*",
        default=[0.0, 1.0],
    )

    ap.add_argument(
        "--subsampling-frac", "--ceiling-frac",
        dest="subsampling_frac",
        type=float,
        default=0.9,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--expected-betas",
        type=float,
        nargs="+",
        default=list(DEFAULT_EXPECTED_BETAS),
        help=(
            "conjunto exacto de betas que debe existir en cada grupo; "
            "por defecto: 0 0.2 0.4 0.6 0.8 1"
        ),
    )

    args = ap.parse_args()

    if not args.expected_betas:
        raise ValueError("--expected-betas debe contener al menos un valor.")

    expected_rounded = [round(float(b), 3) for b in args.expected_betas]
    if len(expected_rounded) != len(set(expected_rounded)):
        raise ValueError("--expected-betas contiene valores duplicados.")

    if any(not 0.0 <= b <= 1.0 for b in expected_rounded):
        raise ValueError("Todos los betas esperados deben estar entre 0 y 1.")

    if args.n_perm < 0:
        raise ValueError("--n-perm no puede ser negativo.")

    if args.n_subsampling < 0:
        raise ValueError("--n-subsampling no puede ser negativo.")
    if args.n_leiden_repeats < 0:
        raise ValueError("--n-leiden-repeats no puede ser negativo.")

    if not 0 < args.subsampling_frac <= 1:
        raise ValueError("--subsampling-frac debe estar en el intervalo (0, 1].")

    mlflow.set_tracking_uri(args.tracking_uri)

    rng = np.random.default_rng(args.seed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        redes = cargar_redes(args.experiment, tmp)

        print(f"{len(redes)} redes con partición")

        if not redes:
            raise SystemExit(
                "No se encontraron redes con particiones válidas."
            )

        cache_E = {}
        cache_techo = {}

        def aristas(key):
            """
            Conjunto de aristas i<j, independientemente del signo.
            """
            if key not in cache_E:
                A = cargar_adyacencia(redes[key], tmp)

                cache_E[key] = (
                    sp.triu(A != 0, k=1).tocsr()
                )

            return cache_E[key]

        def techo(key):
            if (
                args.n_subsampling == 0
                or key[-1] not in args.subsampling_betas
            ):
                return np.nan

            if key not in cache_techo:
                A = cargar_adyacencia(redes[key], tmp)

                cache_techo[key] = ari_submuestreo(
                    A,
                    redes[key]["labels"],
                    args.n_subsampling,
                    args.subsampling_frac,
                    rng,
                )

            return cache_techo[key]

        # Resumen de cada una de las redes: conectividad, componente gigante,
        # cobertura de partición, comunidades y estabilidad de Leiden.
        network_rows = []
        membership_rows = []
        profile_rows = []
        for idx, key in enumerate(sorted(redes)):
            red = redes[key]
            A = cargar_adyacencia(red, tmp)
            summary, communities = resumir_red(
                red, A, args.n_leiden_repeats, args.seed + idx
            )
            network_rows.append(summary)
            mem, prof = exportar_comunidades(red, communities)
            membership_rows.extend(mem)
            profile_rows.extend(prof)

        pd.DataFrame(network_rows).to_csv(tmp / "network_summary.csv", index=False)
        pd.DataFrame(membership_rows).to_csv(tmp / "community_membership.csv", index=False)
        pd.DataFrame(profile_rows).to_csv(tmp / "community_profiles.csv", index=False)

        filas = []

        grupos = sorted({k[:4] for k in redes})

        for g in grupos:
            # Validar primero que el barrido esté completo.
            validar_betas_esperados(redes, g, args.expected_betas)

            # Validación obligatoria antes de comparar índices.
            validar_universo_nodos(redes, g)

            betas = sorted(
                k[-1]
                for k in redes
                if k[:4] == g
            )

            print(
                f"Grupo {g}: {len(betas)} betas "
                f"({betas[0]} - {betas[-1]})"
            )

            # Comparaciones por parejas sobre intersecciones específicas.
            for ba, bb in combinations(betas, 2):
                fila = comparar_pareja(
                    g,
                    ba,
                    bb,
                    redes,
                    aristas,
                    techo,
                    args,
                    rng,
                )

                fila["extremos"] = (
                    ba == betas[0] and bb == betas[-1]
                )

                filas.append(fila)

            # Comparaciones adicionales sobre la intersección de todos
            # los betas. Se guardan en filas separadas para no mezclar
            # universos de nodos ni duplicar métricas.
            filas_all, n_common_all = comparar_interseccion_total(
                g,
                betas,
                redes,
                args,
                rng,
            )

            for fila_all in filas_all:
                fila_all["extremos"] = (
                    fila_all["beta_a"] == betas[0]
                    and fila_all["beta_b"] == betas[-1]
                )

                fila_all["comparison_type"] = "common_all_betas"

                filas.append(fila_all)

            print(
                f"  Intersección común de todos los betas: "
                f"{n_common_all} nodos"
            )

        df = pd.DataFrame(filas)

        csv = tmp / "partition_comparison.csv"

        df.to_csv(csv, index=False)

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "partition_comparison.csv", index=False)
        pd.DataFrame(network_rows).to_csv(output_dir / "network_summary.csv", index=False)
        pd.DataFrame(membership_rows).to_csv(output_dir / "community_membership.csv", index=False)
        pd.DataFrame(profile_rows).to_csv(output_dir / "community_profiles.csv", index=False)

        mlflow.set_experiment(args.out_experiment)

        with mlflow.start_run(
            run_name=f"compare_{args.experiment}"
        ):
            mlflow.log_params(
                dict(
                    source_experiment=args.experiment,
                    n_perm=args.n_perm,
                    n_subsampling=args.n_subsampling,
                    n_leiden_repeats=args.n_leiden_repeats,
                    subsampling_frac=args.subsampling_frac,
                    seed=args.seed,
                    expected_betas=",".join(
                        str(round(float(b), 3))
                        for b in args.expected_betas
                    ),
                )
            )

            mlflow.log_artifact(str(csv))
            mlflow.log_artifact(str(tmp / "network_summary.csv"))
            mlflow.log_artifact(str(tmp / "community_membership.csv"))
            mlflow.log_artifact(str(tmp / "community_profiles.csv"))

            # Métricas de comparaciones por parejas.
            df_pair = df[
                df.get(
                    "comparison_type",
                    pd.Series("pairwise", index=df.index),
                ).isna()
                | (
                    df.get(
                        "comparison_type",
                        pd.Series("pairwise", index=df.index),
                    )
                    == "pairwise"
                )
            ]

            for _, r in df_pair[df_pair.extremos].iterrows():
                p = (
                    f"{r.dataset}/{r.level}/"
                    f"d{r.delta}/{r.rank_by}"
                )

                for m in (
                    "nmi",
                    "ari",
                    "vi_norm",
                    "n_common",
                    "jaccard_ratio_uniform",
                ):
                    if pd.notna(r.get(m)):
                        mlflow.log_metric(
                            f"{p}/{m}",
                            float(r[m]),
                        )

            # Métricas de intersección común de todos los betas.
            df_all = df[
                df.get(
                    "comparison_type",
                    pd.Series(index=df.index, dtype=object),
                )
                == "common_all_betas"
            ]

            for _, r in df_all[df_all.extremos].iterrows():
                p = (
                    f"{r.dataset}/{r.level}/"
                    f"d{r.delta}/{r.rank_by}"
                )

                for m in (
                    "nmi_all",
                    "ari_all",
                    "vi_norm_all",
                    "n_common_all",
                ):
                    if pd.notna(r.get(m)):
                        mlflow.log_metric(
                            f"{p}/{m}",
                            float(r[m]),
                        )

    cols = [
        "dataset",
        "level",
        "delta",
        "n_common",
        "frac_common",
        "nmi",
        "nmi_null_p95",
        "ari",
        "vi_norm",
        "jaccard_ratio_uniform",
        "subsample_ari_a",
        "subsample_ari_b",
    ]

    print("\nComparaciones extremas por parejas:")

    df_pair = df[
        df.get(
            "comparison_type",
            pd.Series("pairwise", index=df.index),
        ).isna()
        | (
            df.get(
                "comparison_type",
                pd.Series("pairwise", index=df.index),
            )
            == "pairwise"
        )
    ]

    if not df_pair.empty:
        print(
            df_pair[df_pair.extremos][
                [c for c in cols if c in df_pair]
            ].round(3).to_string(index=False)
        )

    print("\nComparaciones extremas sobre la intersección común:")

    df_all = df[
        df.get(
            "comparison_type",
            pd.Series(index=df.index, dtype=object),
        )
        == "common_all_betas"
    ]

    cols_all = [
        "dataset",
        "level",
        "delta",
        "n_common_all",
        "nmi_all",
        "nmi_null_p95_all",
        "ari_all",
        "vi_norm_all",
    ]

    if not df_all.empty:
        print(
            df_all[df_all.extremos][
                [c for c in cols_all if c in df_all]
            ].round(3).to_string(index=False)
        )

    print(f"\nTodos los CSV se guardaron en: {Path(args.output_dir).resolve()}")
    print("Archivos: partition_comparison.csv, network_summary.csv, "
          "community_membership.csv y community_profiles.csv")


if __name__ == "__main__":
    main()
