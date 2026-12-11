import numpy as np 
import networkx as nx
import pandas as pd
import igraph as ig
import leidenalg as la 

def get_components_matrix(matriz_adyacencia,threshold = 0.95):
    # G = nx.from_pandas_adjacency(matriz_adyacencia)
    # threshold = 0.95
    matriz_adyacencia = pd.DataFrame(matriz_adyacencia)
    A = matriz_adyacencia.copy()
    A = A.fillna(0)
    A[A.abs() < threshold] = 0
    arr = A.to_numpy(copy=True)
    np.fill_diagonal(arr, 0)
    A = pd.DataFrame(arr, index=A.index, columns=A.columns)

    G = nx.from_pandas_adjacency(A)


    metricas = {
    "nodos": G.number_of_nodes(),
    "aristas": G.number_of_edges(),
    "densidad": nx.density(G),
    "componentes_conectadas": nx.number_connected_components(G)
    }

    componentes = sorted(
    nx.connected_components(G),
    key=len,
    reverse=True
    )

    tamanhos = [len(c) for c in componentes[:20]]

    return G, metricas, componentes, tamanhos


def divide_net(Gc):
    G_positivo = nx.Graph()
    G_negativo = nx.Graph()
    G_positivo.add_nodes_from(Gc.nodes(data=True))
    G_negativo.add_nodes_from(Gc.nodes(data=True))

    for u, v, data in Gc.edges(data=True):

        peso = data['weight']

        # Red positiva
        if peso > 0:
            G_positivo.add_edge(u, v, weight=peso)

        # Red negativa (cambiando signo)
        elif peso < 0:
            G_negativo.add_edge(u, v, weight=-peso)

    return G_positivo, G_negativo

def get_comunnities(G_positivo):
    ig_pos = ig.Graph.from_networkx(G_positivo)

    part_pos = la.find_partition(
        ig_pos,
        la.ModularityVertexPartition,
        weights='weight'
    )

    D  = {}
    for i, community in enumerate(part_pos):

        nodes = [ig_pos.vs[v]["_nx_name"] for v in community]
        D[i] = nodes 
    return D

# BETTER IMPLEMENTATION
from itertools import combinations
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def run_leiden(ig_g, seed, resolution=None):
    if resolution is None:
        part = la.find_partition(
            ig_g, la.ModularityVertexPartition,
            weights='weight', n_iterations=-1, seed=seed
        )
    else:
        part = la.find_partition(
            ig_g, la.RBConfigurationVertexPartition,
            weights='weight', resolution_parameter=resolution,
            n_iterations=-1, seed=seed
        )
    return np.array(part.membership), part.quality()


# def consensus_communities(G, n_runs=100, n_consensus_iter=5, resolution=None):
#     ig_g = ig.Graph.from_networkx(G)
#     n = ig_g.vcount()

#     # 1) Muchas ejecuciones con semillas distintas
#     memberships, qualities = [], []
#     for seed in range(n_runs):
#         m, q = run_leiden(ig_g, seed, resolution)
#         memberships.append(m)
#         qualities.append(q)

#     # 2) Estabilidad entre ejecuciones
#     aris = [adjusted_rand_score(a, b) for a, b in combinations(memberships, 2)]
#     nmis = [normalized_mutual_info_score(a, b) for a, b in combinations(memberships, 2)]
#     n_comms = [len(set(m)) for m in memberships]

#     # 3) Consenso vía matriz de co-asignación
#     def coassoc(mems):
#         C = np.zeros((n, n))
#         for m in mems:
#             C += (m[:, None] == m[None, :])
#         return C / len(mems)

#     C = coassoc(memberships)
#     for _ in range(n_consensus_iter):
#         np.fill_diagonal(C, 0)
#         C[C < 0.5] = 0                      # umbral típico
#         g_c = ig.Graph.Weighted_Adjacency(C.tolist(), mode="undirected", loops=False)
#         mems_c = []
#         for seed in range(n_runs):
#             part = la.find_partition(
#                 g_c, la.ModularityVertexPartition,
#                 weights='weight', n_iterations=-1, seed=seed
#             )
#             mems_c.append(np.array(part.membership))
#         C_new = coassoc(mems_c)
#         if np.array_equal(C_new, C) or set(np.unique(C_new)) <= {0.0, 1.0}:
#             C = C_new
#             break
#         C = C_new

#     # Partición de consenso final
#     g_c = ig.Graph.Weighted_Adjacency(C.tolist(), mode="undirected", loops=False)
#     final = np.array(la.find_partition(
#         g_c, la.ModularityVertexPartition, weights='weight',
#         n_iterations=-1, seed=0).membership)

#     # 4) Estabilidad por nodo: co-asignación media con los miembros de su comunidad final
#     C0 = coassoc(memberships)
#     node_stability = np.array([
#         C0[i, final == final[i]].mean() for i in range(n)
#     ])

#     names = ig_g.vs["_nx_name"]
#     communities = {}
#     for idx, c in enumerate(final):
#         communities.setdefault(int(c), []).append(names[idx])

#     report = {
#         "n_runs": n_runs,
#         "modularity_mean": np.mean(qualities), "modularity_std": np.std(qualities),
#         "n_communities_mean": np.mean(n_comms),"n_communities_min": int(min(n_comms)),
#         "n_communities_max": int(max(n_comms)),
#         "ARI_mean": np.mean(aris), "ARI_min": np.min(aris),
#         "NMI_mean": np.mean(nmis),
#        # "node_stability": dict(zip(names, node_stability)),
#     }
#     return communities, report



# def consensus_communities(
#     G,
#     n_runs=100,
#     n_consensus_iter=5,
#     resolution=None,
#     consensus_runs=30,
#     consensus_threshold=0.5,
# ):
#     ig_g = ig.Graph.from_networkx(G)
#     n = ig_g.vcount()

#     if n == 0:
#         return {}, {
#             "n_runs": 0,
#             "modularity_mean": np.nan,
#             "modularity_std": np.nan,
#             "n_communities_mean": np.nan,
#             "n_communities_min": 0,
#             "n_communities_max": 0,
#             "ARI_mean": np.nan,
#             "ARI_min": np.nan,
#             "NMI_mean": np.nan,
#         }

#     # ---------------------------------------------------------
#     # 1. EJECUCIONES INDEPENDIENTES DE LEIDEN
#     # ---------------------------------------------------------

#     memberships, qualities = [], []

#     for seed in range(n_runs):
#         m, q = run_leiden(ig_g, seed, resolution)
#         memberships.append(m)
#         qualities.append(q)

#     # Estabilidad entre ejecuciones iniciales.
#     aris = [
#         adjusted_rand_score(a, b)
#         for a, b in combinations(memberships, 2)
#     ]

#     nmis = [
#         normalized_mutual_info_score(a, b)
#         for a, b in combinations(memberships, 2)
#     ]

#     n_comms = [len(np.unique(m)) for m in memberships]

#     # ---------------------------------------------------------
#     # 2. MATRIZ DE COASIGNACIÓN
#     # ---------------------------------------------------------

#     def coassoc(mems):
#         C = np.zeros((n, n), dtype=float)

#         for m in mems:
#             C += (m[:, None] == m[None, :])

#         C /= len(mems)
#         return C

#     C = coassoc(memberships)

#     # ---------------------------------------------------------
#     # 3. CONSENSO ITERATIVO
#     # ---------------------------------------------------------

#     consensus_converged = False

#     for iteration in range(n_consensus_iter):

#         # Conservamos C completa; solo eliminamos la diagonal
#         # en la matriz utilizada para construir el grafo.
#         A = C.copy()
#         np.fill_diagonal(A, 0)

#         A[A < consensus_threshold] = 0

#         g_c = ig.Graph.Weighted_Adjacency(
#             A.tolist(),
#             mode="undirected",
#             loops=False,
#         )

#         mems_c = []

#         for seed in range(consensus_runs):
#             part = la.find_partition(
#                 g_c,
#                 la.ModularityVertexPartition,
#                 weights="weight",
#                 n_iterations=-1,
#                 seed=seed,
#             )
#             mems_c.append(np.array(part.membership))

#         C_new = coassoc(mems_c)

#         if np.allclose(C_new, C, atol=1e-8):
#             C = C_new
#             consensus_converged = True
#             break

#         C = C_new

#     # ---------------------------------------------------------
#     # 4. PARTICIÓN FINAL DE CONSENSO
#     # ---------------------------------------------------------

#     A = C.copy()
#     np.fill_diagonal(A, 0)
#     A[A < consensus_threshold] = 0

#     g_c = ig.Graph.Weighted_Adjacency(
#         A.tolist(),
#         mode="undirected",
#         loops=False,
#     )

#     final_part = la.find_partition(
#         g_c,
#         la.ModularityVertexPartition,
#         weights="weight",
#         n_iterations=-1,
#         seed=0,
#     )

#     final = np.array(final_part.membership)

#     # ---------------------------------------------------------
#     # 5. ESTABILIDAD POR NODO
#     # ---------------------------------------------------------

#     C0 = coassoc(memberships)

#     node_stability = np.array([
#         C0[i, final == final[i]].mean()
#         for i in range(n)
#     ])

#     # ---------------------------------------------------------
#     # 6. ETIQUETAS Y MÉTRICAS
#     # ---------------------------------------------------------

#     names = ig_g.vs["_nx_name"]

#     communities = {}

#     for idx, c in enumerate(final):
#         communities.setdefault(int(c), []).append(names[idx])

#     report = {
#         "n_runs": n_runs,
#         "modularity_mean": float(np.mean(qualities)),
#         "modularity_std": float(np.std(qualities)),
#         "n_communities_mean": float(np.mean(n_comms)),
#         "n_communities_min": int(min(n_comms)),
#         "n_communities_max": int(max(n_comms)),
#         "ARI_mean": float(np.mean(aris)) if aris else np.nan,
#         "ARI_min": float(np.min(aris)) if aris else np.nan,
#         "NMI_mean": float(np.mean(nmis)) if nmis else np.nan,
#         "consensus_converged": int(consensus_converged),
#         "consensus_iterations": iteration + 1,
#         "consensus_runs": consensus_runs,
#         "node_stability_mean": float(np.mean(node_stability)),
#         "node_stability_min": float(np.min(node_stability)),
#     }

#     return communities, report



def consensus_communities(
    G,
    n_runs=100,
    n_consensus_iter=5,
    resolution=None,
    consensus_runs=30,
    consensus_threshold=0.5,
):
    """
    Detecta comunidades mediante Leiden y construye una partición de consenso.

    1. Ejecuta Leiden n_runs veces con semillas distintas.
    2. Mide la estabilidad entre las particiones iniciales.
    3. Construye una matriz de coasignación.
    4. Refina iterativamente la matriz mediante nuevas ejecuciones de Leiden.
    5. Obtiene la partición final de consenso.
    6. Calcula estabilidad por nodo respecto de la partición final.

    Si el grafo de consenso queda sin aristas, utiliza como alternativa
    la mejor partición de las ejecuciones iniciales, según su calidad.
    """

    # ---------------------------------------------------------
    # 0. VALIDACIONES
    # ---------------------------------------------------------

    if n_runs < 1:
        raise ValueError("n_runs debe ser >= 1.")

    if n_consensus_iter < 1:
        raise ValueError("n_consensus_iter debe ser >= 1.")

    if consensus_runs < 1:
        raise ValueError("consensus_runs debe ser >= 1.")

    if not 0 <= consensus_threshold <= 1:
        raise ValueError("consensus_threshold debe estar entre 0 y 1.")

    ig_g = ig.Graph.from_networkx(G)
    n = ig_g.vcount()

    # Informe vacío para grafos sin nodos o sin aristas.
    if n == 0 or ig_g.ecount() == 0:
        return {}, {
            "n_runs": 0,
            "partition_quality_mean": np.nan,
            "partition_quality_std": np.nan,
            "n_communities_mean": np.nan,
            "n_communities_min": 0,
            "n_communities_max": 0,
            "ARI_mean": np.nan,
            "ARI_min": np.nan,
            "NMI_mean": np.nan,
            "consensus_converged": 0,
            "consensus_iterations": 0,
            "consensus_runs": consensus_runs,
            "consensus_fallback": 1,
            "node_stability_mean": np.nan,
            "node_stability_min": np.nan,
        }

    # ---------------------------------------------------------
    # Función auxiliar: coasignación
    # ---------------------------------------------------------

    def coassoc(memberships):
        C = np.zeros((n, n), dtype=float)

        for membership in memberships:
            C += (
                membership[:, None] == membership[None, :]
            )

        C /= len(memberships)
        return C

    # ---------------------------------------------------------
    # 1. EJECUCIONES INDEPENDIENTES DE LEIDEN
    # ---------------------------------------------------------

    memberships = []
    qualities = []

    for seed in range(n_runs):
        membership, quality = run_leiden(
            ig_g,
            seed,
            resolution,
        )

        memberships.append(membership)
        qualities.append(quality)

    # Estabilidad entre ejecuciones iniciales.
    aris = [
        adjusted_rand_score(a, b)
        for a, b in combinations(memberships, 2)
    ]

    nmis = [
        normalized_mutual_info_score(a, b)
        for a, b in combinations(memberships, 2)
    ]

    n_comms = [
        len(np.unique(m))
        for m in memberships
    ]

    # Mejor partición inicial: se utiliza como alternativa
    # si el grafo de consenso queda sin aristas.
    best_idx = int(np.argmax(qualities))
    best_membership = memberships[best_idx].copy()

    # ---------------------------------------------------------
    # 2. MATRIZ DE COASIGNACIÓN INICIAL
    # ---------------------------------------------------------

    C = coassoc(memberships)

    # ---------------------------------------------------------
    # 3. CONSENSO ITERATIVO
    # ---------------------------------------------------------

    consensus_converged = False
    consensus_fallback = False
    consensus_iterations = 0

    final = None

    for iteration in range(n_consensus_iter):

        consensus_iterations = iteration + 1

        # La diagonal se conserva en C, pero se elimina
        # al construir el grafo.
        A = C.copy()
        np.fill_diagonal(A, 0)

        A[A < consensus_threshold] = 0

        # Si el umbral elimina todas las aristas,
        # no existe información relacional para el consenso.
        if not np.any(A > 0):
            consensus_fallback = True
            break

        g_c = ig.Graph.Weighted_Adjacency(
            A.tolist(),
            mode="undirected",
            loops=False,
        )

        mems_c = []

        for seed in range(consensus_runs):

            # Utiliza el mismo criterio de partición que
            # las ejecuciones iniciales, incluyendo resolution.
            membership, _ = run_leiden(
                g_c,
                seed,
                resolution,
            )

            mems_c.append(membership)

        C_new = coassoc(mems_c)

        # Convergencia de la matriz de coasignación.
        if np.allclose(C_new, C, atol=1e-8):

            C = C_new
            consensus_converged = True
            break

        C = C_new

    # ---------------------------------------------------------
    # 4. PARTICIÓN FINAL DE CONSENSO
    # ---------------------------------------------------------

    if not consensus_fallback:

        A = C.copy()
        np.fill_diagonal(A, 0)

        A[A < consensus_threshold] = 0

        if not np.any(A > 0):
            consensus_fallback = True

        else:
            g_c = ig.Graph.Weighted_Adjacency(
                A.tolist(),
                mode="undirected",
                loops=False,
            )

            final, _ = run_leiden(
                g_c,
                seed=0,
                resolution=resolution,
            )

    # Si el consenso no pudo construirse, utilizamos
    # la mejor partición de las ejecuciones iniciales.
    if consensus_fallback:
        final = best_membership

    # ---------------------------------------------------------
    # 5. ESTABILIDAD POR NODO
    # ---------------------------------------------------------

    C0 = coassoc(memberships)

    node_stability = np.full(n, np.nan)

    for i in range(n):

        # Miembros de la comunidad final del nodo i.
        members = np.where(final == final[i])[0]

        # Excluimos el propio nodo: su coasignación consigo
        # mismo siempre sería 1 y sesgaría el resultado.
        members = members[members != i]

        # Para comunidades unitarias no hay otros nodos
        # con los cuales evaluar la estabilidad.
        if len(members) > 0:
            node_stability[i] = C0[i, members].mean()

    valid_stability = node_stability[
        np.isfinite(node_stability)
    ]

    if len(valid_stability) > 0:
        node_stability_mean = float(np.mean(valid_stability))
        node_stability_min = float(np.min(valid_stability))
    else:
        node_stability_mean = np.nan
        node_stability_min = np.nan

    # ---------------------------------------------------------
    # 6. ETIQUETAS DE COMUNIDADES
    # ---------------------------------------------------------

    names = ig_g.vs["_nx_name"]

    communities = {}

    for idx, community_id in enumerate(final):
        communities.setdefault(
            int(community_id), []
        ).append(names[idx])

    # ---------------------------------------------------------
    # 7. INFORME
    # ---------------------------------------------------------

    report = {
        "n_runs": n_runs,

        # Calidad media de las particiones iniciales.
        # Con resolution=None corresponde a modularidad.
        "partition_quality_mean": float(np.mean(qualities)),
        "partition_quality_std": float(np.std(qualities)),

        "n_communities_mean": float(np.mean(n_comms)),
        "n_communities_min": int(min(n_comms)),
        "n_communities_max": int(max(n_comms)),

        # Estabilidad algorítmica entre ejecuciones iniciales.
        "ARI_mean": float(np.mean(aris)) if aris else np.nan,
        "ARI_min": float(np.min(aris)) if aris else np.nan,
        "NMI_mean": float(np.mean(nmis)) if nmis else np.nan,

        # Diagnóstico del procedimiento de consenso.
        "consensus_converged": int(consensus_converged),
        "consensus_iterations": consensus_iterations,
        "consensus_runs": consensus_runs,
        "consensus_fallback": int(consensus_fallback),

        # Estabilidad de los nodos respecto de la partición final.
        "node_stability_mean": node_stability_mean,
        "node_stability_min": node_stability_min,
    }

    return communities, report
