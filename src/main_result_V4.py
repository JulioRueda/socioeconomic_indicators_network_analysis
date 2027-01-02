"""
V4 · Efecto de β en la red.

Pregunta: ¿los cambios de estructura en las redes integradas se deben a la
correspondencia original entre la información semántica y la temporal, o se
explican solo por las propiedades matemáticas de combinar dos matrices?

Diseño
------
* Niveles None y Unit x embeddings Jina y BGE x δ ∈ {0.005, 0.01}
  -> 8 redes por valor de β.
* Combinación en RANGOS:  S = (1-β)·rango(Mσ) + β·rango(Mτ).
  Se conservan las K = round(δ·n_pares) parejas con mayor S.
* β = 0, 0.2, ..., 1 (lista `betas` del config).
* Nulo: Mτ -> P·Mτ·Pᵀ (la misma permutación en filas y columnas), 20 veces.
* Métricas: cobertura del gigante, tamaño del segundo componente, fracción de
  nodos en componentes >= 10, número de componentes y agrupamiento.

Uso (desde la raíz del proyecto, junto a normalizar_nombres.py)
---------------------------------------------------------------
Parámetros en configs/config_v4.yaml:

    python efecto_beta_v4.py
    python efecto_beta_v4.py n_perm=99
    python efecto_beta_v4.py --config-name otra_config

Salidas (en output_dir)
---------------------
redes.csv                 una fila por red construida (observada y permutada)
resumen.csv               observado frente a nulo, por red, β y métrica
ganancia_cobertura.csv    gigante(β) - máx(gigante semántico, gigante temporal)
referencia_aleatoria.csv  redes aleatorias con el mismo n y K
diagnostico_escala.csv    dispersión de σ y ρ, peso de τ, correlación σ-τ
tabla_V4.tex              tablas LaTeX para el manuscrito
fig_<metrica>.png/.pdf    observado frente a la banda del nulo
configuracion.json        parámetros de la ejecución
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
os.environ["HYDRA_FULL_ERROR"] = "1"

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from omegaconf import DictConfig, OmegaConf
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics.pairwise import cosine_similarity

METRICAS = {
    "cobertura_gigante": "Cobertura del componente gigante",
    "segundo_componente": "Tamaño del segundo componente",
    "frac_comp_ge10": "Fracción de nodos en componentes ≥ 10",
    "n_componentes": "Número de componentes",
    "agrupamiento": "Coeficiente de agrupamiento medio",
    "transitividad": "Transitividad",
}
METRICAS_COMUNIDADES = {
    "n_comunidades": "Número de comunidades (gigante)",
    "tam_medio_comunidad": "Tamaño medio de comunidad",
    "modularidad": "Modularidad",
}
CLAVES = ["embedding", "nivel", "delta", "beta"]


# ---------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------
def leer_config(cfg: DictConfig) -> dict:
    """Convierte y valida el YAML antes de empezar a calcular."""
    faltan = OmegaConf.missing_keys(cfg)
    if faltan:
        raise ValueError(
            f"Complete en el config (o por línea de comandos): {sorted(faltan)}"
        )
    c = OmegaConf.to_container(cfg, resolve=True)

    obligatorias = {
        "experiment_name", "embeddings", "levels", "deltas", "betas",
        "n_perm", "seed", "tau", "communities", "data_dir", "output_dir",
        "use_mlflow",
    }
    if obligatorias - set(c):
        raise ValueError(f"Faltan claves: {sorted(obligatorias - set(c))}")

    if any(not 0 <= b <= 1 for b in c["betas"]):
        raise ValueError("cada β debe estar entre 0 y 1")
    if any(not 0 < d < 1 for d in c["deltas"]):
        raise ValueError("cada δ debe estar entre 0 y 1")
    if c["n_perm"] < 1:
        raise ValueError("n_perm debe ser >= 1")
    if c["tau"] not in ("signed", "abs"):
        raise ValueError("tau debe ser 'signed' o 'abs'")

    for db in c["embeddings"].values():
        ruta = ruta_datos(c, db)
        if not ruta.exists():
            raise FileNotFoundError(ruta)
    return c


def ruta_datos(c: dict, db: str) -> Path:
    return Path(c["data_dir"]) / f"{db}_SERIES_EMB.parquet"


# ---------------------------------------------------------------------
# Datos y matrices
# ---------------------------------------------------------------------
@lru_cache(maxsize=None)
def leer_parquet(ruta: str) -> pd.DataFrame:
    return pd.read_parquet(ruta)


def cargar(ruta: Path, nivel: str) -> pd.DataFrame:
    """Carga y agrupa igual que main_resultB.py."""
    df = leer_parquet(str(ruta)).copy()

    faltan = {"indicador", "serie", "embedding"} - set(df.columns)
    if faltan:
        raise KeyError(f"{ruta}: faltan las columnas {sorted(faltan)}")

    if nivel != "ninguno":
        from normalizar_nombres import (
            grupos_por_nombre,
            seleccionar_variables_representativas,
        )

        codes, resumen = grupos_por_nombre(df["indicador"], nivel=nivel)
        df["codes"] = codes
        df = seleccionar_variables_representativas(df)
        print(resumen)

    return df.reset_index(drop=True)


def similitudes(df: pd.DataFrame, modo_tau: str):
    """Devuelve (σ, τ) como vectores del triángulo superior."""
    with np.errstate(invalid="ignore", divide="ignore"):
        M_tau = np.corrcoef(np.vstack(df["serie"]))
    M_sigma = cosine_similarity(np.vstack(df["embedding"]))

    iu = np.triu_indices(len(df), k=1)
    sigma, tau = M_sigma[iu], M_tau[iu]

    if not np.isfinite(sigma).all():
        raise ValueError("Mσ contiene NaN/inf: revise los embeddings.")
    if not np.isfinite(tau).all():
        raise ValueError(
            "Mτ contiene NaN/inf: suele deberse a series constantes o con huecos."
        )
    if modo_tau == "abs":
        tau = np.abs(tau)
    return sigma, tau


def permutar_pares(vector, perm, iu):
    """Equivale a tomar el triángulo superior de P·M·Pᵀ."""
    n = len(perm)
    M = np.zeros((n, n), dtype=vector.dtype)
    M[iu] = vector
    M += M.T
    return M[perm[iu[0]], perm[iu[1]]]


def seleccionar_top_k(score, K, desempate):
    """
    Índices de las K parejas con mayor score.

    Al combinar rangos hay muchos empates exactos; los del corte se resuelven
    con una clave aleatoria fija, para no favorecer a las primeras filas.
    """
    corte = np.partition(score, -K)[-K]
    arriba = np.flatnonzero(score > corte)
    empatados = np.flatnonzero(score == corte)
    faltan = K - arriba.size
    if faltan < empatados.size:
        empatados = empatados[np.argpartition(desempate[empatados], faltan - 1)[:faltan]]
    return np.concatenate([arriba, empatados])


# ---------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------
def adyacencia(idx, iu, n):
    i, j = iu[0][idx], iu[1][idx]
    filas = np.concatenate([i, j])
    columnas = np.concatenate([j, i])
    return sp.csr_matrix(
        (np.ones(filas.size, dtype=np.int64), (filas, columnas)), shape=(n, n)
    )


def metricas_red(A):
    """
    n_componentes incluye los nodos aislados (cada uno es un componente).
    El agrupamiento medio promedia sobre todos los nodos (grado < 2 cuenta 0),
    igual que networkx.average_clustering.
    """
    n = A.shape[0]
    n_comp, etiquetas = connected_components(A, directed=False)
    tam = np.sort(np.bincount(etiquetas))[::-1]

    grado = np.asarray(A.sum(axis=1)).ravel()
    cerradas = np.asarray((A @ A).multiply(A).sum(axis=1)).ravel()  # 2·triángulos
    posibles = grado * (grado - 1)
    local = np.divide(cerradas, posibles, out=np.zeros(n), where=posibles > 0)

    return {
        "cobertura_gigante": tam[0] / n,
        "tam_gigante": int(tam[0]),
        "segundo_componente": int(tam[1]) if tam.size > 1 else 0,
        "frac_comp_ge10": tam[tam >= 10].sum() / n,
        "n_componentes": int(n_comp),
        "n_componentes_no_triviales": int((tam > 1).sum()),
        "n_aislados": int((tam == 1).sum()),
        "agrupamiento": float(local.mean()),
        "transitividad": float(cerradas.sum() / posibles.sum()) if posibles.sum() else 0.0,
        "aristas": int(A.nnz // 2),
        "grado_medio": float(grado.mean()),
    }


def metricas_comunidades(idx, score, iu, n):
    """Consenso de Leiden sobre el componente gigante, ponderado por el rango."""
    from build_net import consensus_communities

    G = nx.Graph()
    G.add_nodes_from(range(n))
    pesos = score[idx] / score.size  # en (0, 1]
    G.add_weighted_edges_from(
        zip(iu[0][idx].tolist(), iu[1][idx].tolist(), pesos.tolist())
    )
    Gc = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    comms, _ = consensus_communities(Gc)
    if not comms:
        raise RuntimeError("El consenso no devolvió una partición.")
    grupos = [{int(v) for v in nodos} for nodos in comms.values()]

    return {
        "n_comunidades": len(grupos),
        "tam_medio_comunidad": float(np.mean([len(g) for g in grupos])),
        "modularidad": nx.community.modularity(Gc, grupos),
    }


# ---------------------------------------------------------------------
# Experimento
# ---------------------------------------------------------------------
def ejecutar(c):

    redes, aleatorias, diagnostico = [], [], []

    for i_nivel, (nivel, codigo) in enumerate(c["levels"].items()):
        nombres_previos = None

        for embedding, db in c["embeddings"].items():
            df = cargar(ruta_datos(c, db), codigo)
            n = len(df)
            iu = np.triu_indices(n, k=1)
            n_pares = iu[0].size

            nombres = df["indicador"].tolist()
            if nombres_previos is not None and nombres != nombres_previos:
                print(
                    f"AVISO [{nivel}]: los embeddings no tienen los mismos indicadores "
                    "en el mismo orden. Revise los archivos."
                )
            nombres_previos = nombres

            sigma, tau = similitudes(df, c["tau"])
            r_sigma = rankdata(sigma, method="average")
            r_tau = rankdata(tau, method="average")

            # Las permutaciones dependen solo de (semilla, nivel): Jina y BGE,
            # y todos los β y δ, usan las mismas (diseño pareado).
            rng = np.random.default_rng([c["seed"], i_nivel])
            permutaciones = [rng.permutation(n) for _ in range(c["n_perm"])]
            desempate = rng.random(n_pares)

            # 0 y 1 (fuentes puras) se incluyen siempre.
            betas = sorted({
                round(float(b), 6)
                for b in [0.0, 1.0, *c["betas"]]
            })

            s_sigma, s_tau = sigma.std(), tau.std()
            corr_rangos = np.corrcoef(r_sigma, r_tau)[0, 1]
            for beta in betas:
                v_sigma = ((1 - beta) * s_sigma) ** 2
                v_tau = (beta * s_tau) ** 2
                diagnostico.append({
                    "embedding": embedding, "nivel": nivel, "n_nodos": n,
                    "beta": beta, "sd_sigma": s_sigma, "sd_tau": s_tau,
                    "beta_equilibrio_lineal": s_sigma / (s_sigma + s_tau),
                    # fracción sin contar el término de covarianza
                    "peso_tau_lineal": v_tau / (v_sigma + v_tau),
                    "pearson_sigma_tau": np.corrcoef(sigma, tau)[0, 1],
                    "spearman_sigma_tau": corr_rangos,
                })

            # réplica -1 = observada; 0..n_perm-1 = nulo
            for rep in range(-1, c["n_perm"]):
                rt = r_tau if rep < 0 else permutar_pares(r_tau, permutaciones[rep], iu)

                for beta in betas:
                    score = np.round((1 - beta) * r_sigma + beta * rt, 6)

                    for delta in c["deltas"]:
                        K = int(round(delta * n_pares))
                        if K < 1:
                            raise ValueError(f"δ={delta} produce K={K} con n={n}")

                        idx = seleccionar_top_k(score, K, desempate)
                        fila = {
                            "embedding": embedding, "nivel": nivel,
                            "delta": delta, "beta": beta,
                            "tipo": "observada" if rep < 0 else "nulo",
                            "permutacion": rep, "n_nodos": n,
                        }
                        fila.update(metricas_red(adyacencia(idx, iu, n)))
                        if c["communities"]:
                            fila.update(metricas_comunidades(idx, score, iu, n))
                        redes.append(fila)

                print(
                    f"[{nivel} | {embedding}] "
                    + ("observada" if rep < 0 else f"permutación {rep + 1}/{c["n_perm"]}"),
                    flush=True,
                )

            # Referencia G(n, K): mismo grado medio, sin ninguna estructura.
            rng_er = np.random.default_rng([c["seed"], i_nivel, 1])
            for delta in c["deltas"]:
                K = int(round(delta * n_pares))
                for rep in range(c["n_perm"]):
                    idx = rng_er.choice(n_pares, size=K, replace=False)
                    aleatorias.append({
                        "embedding": embedding, "nivel": nivel, "delta": delta,
                        "repeticion": rep, **metricas_red(adyacencia(idx, iu, n)),
                    })

    return pd.DataFrame(redes), pd.DataFrame(aleatorias), pd.DataFrame(diagnostico)


# ---------------------------------------------------------------------
# Resúmenes
# ---------------------------------------------------------------------
def resumir(redes, metricas):
    filas = []
    for clave, g in redes.groupby(CLAVES, sort=True):
        obs = g[g.tipo == "observada"].iloc[0]
        nulo = g[g.tipo == "nulo"]

        for m in metricas:
            x, v = float(obs[m]), nulo[m].to_numpy(dtype=float)
            sd = v.std(ddof=1) if v.size > 1 else np.nan
            p_mayor = (1 + np.sum(v >= x - 1e-12)) / (v.size + 1)
            p_menor = (1 + np.sum(v <= x + 1e-12)) / (v.size + 1)
            if x > v.max() + 1e-12:
                posicion = "por encima"
            elif x < v.min() - 1e-12:
                posicion = "por debajo"
            else:
                posicion = "dentro"

            filas.append({
                **dict(zip(CLAVES, clave)),
                "metrica": m,
                "observado": x,
                "nulo_media": v.mean(),
                "nulo_sd": sd,
                "nulo_min": v.min(),
                "nulo_max": v.max(),
                "diferencia": x - v.mean(),
                "z": (x - v.mean()) / sd if sd > 1e-12 else np.nan,
                "p_mayor": p_mayor,
                "p_menor": p_menor,
                "posicion_vs_nulo": posicion,
            })
    return pd.DataFrame(filas)


def ganancia_cobertura(redes):
    """
    Prueba directa de "no reproducible por ninguna fuente sola":
    ganancia = cobertura(β) - máx(cobertura(β=0), cobertura(β=1)),
    calculada en la red observada y en cada permutación.
    """
    filas = []
    for (emb, nivel, delta), g in redes.groupby(["embedding", "nivel", "delta"]):
        t = g.pivot(index="permutacion", columns="beta", values="cobertura_gigante")
        ganancia = t.sub(t[[0.0, 1.0]].max(axis=1), axis=0)
        for beta in t.columns:
            if beta in (0.0, 1.0):
                continue
            obs = ganancia.loc[-1, beta]
            nulo = ganancia.loc[ganancia.index >= 0, beta]
            filas.append({
                "embedding": emb, "nivel": nivel, "delta": delta, "beta": beta,
                "ganancia_observada": obs,
                "ganancia_nulo_media": nulo.mean(),
                "ganancia_nulo_min": nulo.min(),
                "ganancia_nulo_max": nulo.max(),
                "p_mayor": (1 + (nulo >= obs - 1e-12).sum()) / (len(nulo) + 1),
                "p_menor": (1 + (nulo <= obs + 1e-12).sum()) / (len(nulo) + 1),
            })
    return pd.DataFrame(filas)


def escribir_latex(resumen, ruta):
    columnas = {
        "cobertura_gigante": ("Gigante", 3),
        "segundo_componente": ("2.º comp.", 1),
        "frac_comp_ge10": (r"Frac. $\geq 10$", 3),
        "n_componentes": ("Comp.", 1),
        "agrupamiento": ("Agrup.", 3),
    }
    bloques = []
    for (emb, nivel, delta), g in resumen.groupby(["embedding", "nivel", "delta"]):
        lineas = [
            r"\begin{table}[ht]", r"\centering", r"\small",
            rf"\caption{{Efecto de $\beta$ ({emb}, {nivel}, $\delta={delta}$). "
            r"Observado (media $\pm$ desviación del nulo).}",
            r"\begin{tabular}{l" + "c" * len(columnas) + "}", r"\hline",
            r"$\beta$ & " + " & ".join(c for c, _ in columnas.values()) + r" \\",
            r"\hline",
        ]
        for beta, gb in g.groupby("beta"):
            gb = gb.set_index("metrica")
            celdas = [f"{beta:g}"]
            for m, (_, d) in columnas.items():
                r = gb.loc[m]
                celdas.append(
                    f"{r.observado:.{d}f} ({r.nulo_media:.{d}f} $\\pm$ {r.nulo_sd:.{d}f})"
                )
            lineas.append(" & ".join(celdas) + r" \\")
        lineas += [r"\hline", r"\end{tabular}", r"\end{table}"]
        bloques.append("\n".join(lineas))
    ruta.write_text("\n\n".join(bloques) + "\n", encoding="utf-8")


def graficar(resumen, aleatorias, metricas, c, salida):
    filas = [(nivel, d) for nivel in c["levels"] for d in c["deltas"]]
    embeddings = list(c["embeddings"])

    for m, titulo in metricas.items():
        fig, ejes = plt.subplots(
            len(filas), len(embeddings),
            figsize=(4.5 * len(embeddings), 2.6 * len(filas)),
            sharex=True, squeeze=False,
        )
        for i, (nivel, delta) in enumerate(filas):
            for j, emb in enumerate(embeddings):
                ax = ejes[i, j]
                s = resumen[
                    (resumen.metrica == m) & (resumen.embedding == emb)
                    & (resumen.nivel == nivel) & (resumen.delta == delta)
                ].sort_values("beta")

                ax.fill_between(s.beta, s.nulo_min, s.nulo_max, color="0.8",
                                label="Nulo (mín–máx)")
                ax.plot(s.beta, s.nulo_media, "--", color="0.4", label="Nulo (media)")
                ax.plot(s.beta, s.observado, "o-", color="C0", label="Observado")
                if m in ("cobertura_gigante", "agrupamiento"):
                    er = aleatorias[
                        (aleatorias.embedding == emb) & (aleatorias.nivel == nivel)
                        & (aleatorias.delta == delta)
                    ]
                    ax.axhline(er[m].mean(), color="C2", ls="-.", lw=1,
                               label="Red aleatoria")

                ax.set_title(f"{emb} · {nivel} · δ={delta:g}", fontsize=9)
                if i == len(filas) - 1:
                    ax.set_xlabel("β (peso temporal)")

        manejadores, etiquetas = ejes[0, 0].get_legend_handles_labels()
        fig.suptitle(titulo)
        fig.legend(manejadores, etiquetas, loc="lower center", ncol=5, fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        for ext in ("png", "pdf"):
            fig.savefig(salida / f"fig_{m}.{ext}", dpi=300)
        plt.close(fig)


def registrar_mlflow(c, salida):
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(c["experiment_name"])
    with mlflow.start_run(run_name=c["experiment_name"]):
        mlflow.log_params({k: str(v) for k, v in c.items()})
        mlflow.log_artifacts(str(salida))


@hydra.main(config_path="configs", config_name="config_v4", version_base=None)
def main(cfg: DictConfig):
    c = leer_config(cfg)
    salida = Path(c["output_dir"])
    salida.mkdir(parents=True, exist_ok=True)

    metricas = dict(METRICAS)
    if c["communities"]:
        metricas.update(METRICAS_COMUNIDADES)

    redes, aleatorias, diagnostico = ejecutar(c)
    resumen = resumir(redes, metricas)
    ganancia = ganancia_cobertura(redes)

    for nombre, tabla in (
        ("redes", redes),
        ("resumen", resumen),
        ("ganancia_cobertura", ganancia),
        ("referencia_aleatoria", aleatorias),
        ("diagnostico_escala", diagnostico),
    ):
        tabla.to_csv(salida / f"{nombre}.csv", index=False)

    escribir_latex(resumen, salida / "tabla_V4.tex")
    graficar(resumen, aleatorias, metricas, c, salida)

    (salida / "configuracion.json").write_text(
        json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if c["use_mlflow"]:
        registrar_mlflow(c, salida)

    print("\nPosición del observado frente al nulo (0 < β < 1):")
    mixtas = resumen[(resumen.beta > 0) & (resumen.beta < 1)]
    print(pd.crosstab(mixtas.metrica, mixtas.posicion_vs_nulo).to_string())
    print(f"\nResultados en: {salida.resolve()}")


if __name__ == "__main__":
    main()
