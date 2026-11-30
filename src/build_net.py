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


def consensus_communities(G, n_runs=100, n_consensus_iter=5, resolution=None):
    ig_g = ig.Graph.from_networkx(G)
    n = ig_g.vcount()

    # 1) Muchas ejecuciones con semillas distintas
    memberships, qualities = [], []
    for seed in range(n_runs):
        m, q = run_leiden(ig_g, seed, resolution)
        memberships.append(m)
        qualities.append(q)

    # 2) Estabilidad entre ejecuciones
    aris = [adjusted_rand_score(a, b) for a, b in combinations(memberships, 2)]
    nmis = [normalized_mutual_info_score(a, b) for a, b in combinations(memberships, 2)]
    n_comms = [len(set(m)) for m in memberships]

    # 3) Consenso vía matriz de co-asignación
    def coassoc(mems):
        C = np.zeros((n, n))
        for m in mems:
            C += (m[:, None] == m[None, :])
        return C / len(mems)

    C = coassoc(memberships)
    for _ in range(n_consensus_iter):
        np.fill_diagonal(C, 0)
        C[C < 0.5] = 0                      # umbral típico
        g_c = ig.Graph.Weighted_Adjacency(C.tolist(), mode="undirected", loops=False)
        mems_c = []
        for seed in range(n_runs):
            part = la.find_partition(
                g_c, la.ModularityVertexPartition,
                weights='weight', n_iterations=-1, seed=seed
            )
            mems_c.append(np.array(part.membership))
        C_new = coassoc(mems_c)
        if np.array_equal(C_new, C) or set(np.unique(C_new)) <= {0.0, 1.0}:
            C = C_new
            break
        C = C_new

    # Partición de consenso final
    g_c = ig.Graph.Weighted_Adjacency(C.tolist(), mode="undirected", loops=False)
    final = np.array(la.find_partition(
        g_c, la.ModularityVertexPartition, weights='weight',
        n_iterations=-1, seed=0).membership)

    # 4) Estabilidad por nodo: co-asignación media con los miembros de su comunidad final
    C0 = coassoc(memberships)
    node_stability = np.array([
        C0[i, final == final[i]].mean() for i in range(n)
    ])

    names = ig_g.vs["_nx_name"]
    communities = {}
    for idx, c in enumerate(final):
        communities.setdefault(int(c), []).append(names[idx])

    report = {
        "n_runs": n_runs,
        "modularity_mean": np.mean(qualities), "modularity_std": np.std(qualities),
        "n_communities_mean": np.mean(n_comms),"n_communities_min": int(min(n_comms)),
        "n_communities_max": int(max(n_comms)),
        "ARI_mean": np.mean(aris), "ARI_min": np.min(aris),
        "NMI_mean": np.mean(nmis),
       # "node_stability": dict(zip(names, node_stability)),
    }
    return communities, report