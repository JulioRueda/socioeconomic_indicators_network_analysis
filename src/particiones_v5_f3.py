"""
V5 + F3 · Particiones y validación externa de comunidades.

1. AMI (en lugar de NMI) y ARI entre particiones de distintos β.
2. Partición de TODOS los nodos: comunidades (consenso de Leiden) dentro del
   gigante, el componente como etiqueta fuera de él y aislados como grupos de uno.
3. Modularidad y número de comunidades: solo descriptivos.
4. F3: para cada etiqueta de `labels`: AMI, fracción de enlaces que unen
   categorías distintas y pureza de las comunidades, con su valor al azar.

Uso (desde la raíz del proyecto, junto a build_net.py y normalizar_nombres.py):
    python particiones_v5_f3.py      # fuente y familia del nombre
    python particiones_tipo.py       # lo mismo con TIPO

Salidas en output_dir:
    principal/       tablas y figuras para la sección 5.4, con seccion_5_4.tex
    suplementario/   tablas y figuras por configuración, con sm.tex
    datos/           CSV con todos los números y las particiones
    vista_previa.tex documento que reúne todo (compilar desde output_dir)
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
os.environ["HYDRA_FULL_ERROR"] = "1"

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.stats import rankdata
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

CLAVES = ["embedding", "nivel", "delta"]

TEXTOS = {
    "en": {
        "emb": "Embedding", "lvl": "Grouping", "label": "Label",
        "mean_matrix": "Agreement between partitions at different values of $\\beta$, "
                       "averaged over {n} configurations. Upper triangle: AMI; lower "
                       "triangle: ARI.",
        "one_matrix": "Agreement between partitions ({c}). Upper triangle: AMI; lower "
                      "triangle: ARI.",
        "extremes": "Agreement between the semantic ($\\beta=0$) and temporal "
                    "($\\beta=1$) partitions.",
        "descr": "Description of each network. Communities and modularity refer to the "
                 "giant component and are not comparable across configurations.",
        "f3": "External labels: {l}. Mean over configurations. Random: expected value "
              "if labels or links were assigned at random. Purity uses communities with "
              "at least two nodes.",
        "f3cfg": "External labels by configuration: {l}.",
        "fig_ami": "AMI between communities and labels as a function of $\\beta$. Lines: "
                   "mean over configurations; bands: range.",
        "fig_cross": "Fraction of links joining different categories. Dotted: random.",
        "fig_pur": "Community purity (communities with at least two nodes). Dotted: random.",
        "fig_heat": "Mean AMI between partitions at different values of $\\beta$.",
        "cross": "Links across categories", "pur": "Purity", "rand": "Random",
        "head": ["Nodes", "Giant", "Giant links", "Isolated", "Communities", "Modularity"],
        "f3head": ["AMI", "Cross links", "Random", "Purity", "Random"],
    },
    "es": {
        "emb": "Embedding", "lvl": "Agrupación", "label": "Etiqueta",
        "mean_matrix": "Coincidencia entre particiones de distintos $\\beta$, promedio "
                       "de {n} configuraciones. Arriba: AMI; abajo: ARI.",
        "one_matrix": "Coincidencia entre particiones ({c}). Arriba: AMI; abajo: ARI.",
        "extremes": "Coincidencia entre la partición semántica ($\\beta=0$) y la "
                    "temporal ($\\beta=1$).",
        "descr": "Descripción de cada red. Comunidades y modularidad corresponden al "
                 "componente gigante y no se comparan entre configuraciones.",
        "f3": "Etiquetas externas: {l}. Media entre configuraciones. Azar: valor esperado "
              "si las etiquetas o los enlaces se asignaran al azar. La pureza usa "
              "comunidades de al menos dos nodos.",
        "f3cfg": "Etiquetas externas por configuración: {l}.",
        "fig_ami": "AMI entre comunidades y etiquetas según $\\beta$. Líneas: media entre "
                   "configuraciones; bandas: rango.",
        "fig_cross": "Fracción de enlaces entre categorías distintas. Punteada: azar.",
        "fig_pur": "Pureza de las comunidades (de al menos dos nodos). Punteada: azar.",
        "fig_heat": "AMI medio entre particiones de distintos $\\beta$.",
        "cross": "Enlaces entre categorías", "pur": "Pureza", "rand": "Azar",
        "head": ["Nodos", "Gigante", "Enlaces gig.", "Aislados", "Comunidades", "Modularidad"],
        "f3head": ["AMI", "Enl. cruzados", "Azar", "Pureza", "Azar"],
    },
}


# ---------------------------------------------------------------------
# Configuración y datos
# ---------------------------------------------------------------------
def leer_config(cfg: DictConfig) -> dict:
    faltan = OmegaConf.missing_keys(cfg)
    if faltan:
        raise ValueError(f"Complete en el config o por línea de comandos: {sorted(faltan)}")
    c = OmegaConf.to_container(cfg, resolve=True)
    c["betas"] = sorted({round(float(b), 6) for b in [0.0, 1.0, *c["betas"]]})
    c["betas_table"] = sorted({round(float(b), 6) for b in c["betas_table"]})
    if not set(c["betas_table"]) <= set(c["betas"]):
        raise ValueError("betas_table debe ser un subconjunto de betas")
    if c["combination"] not in ("rank", "linear"):
        raise ValueError("combination debe ser 'rank' o 'linear'")
    if c["language"] not in TEXTOS:
        raise ValueError("language debe ser 'en' o 'es'")
    return c


def cargar(c: dict, db: str, nivel: str) -> pd.DataFrame:
    """Carga, añade las etiquetas y agrupa como main_resultB.py."""
    ruta = Path(c["data_dir"]) / f"{db}_SERIES_EMB.parquet"
    df = pd.read_parquet(ruta).reset_index(drop=True)

    for nombre, lab in c["labels"].items():
        origen = df
        if lab["file"]:
            extra = pd.read_csv(lab["file"])
            if "original" in extra.columns:
                raise ValueError(
                    f"{lab['file']} se generó cruzando por número y sus etiquetas están "
                    "mal. Vuelva a ejecutar el script recuperar_*.py actual.")
            sin = [n for n, t in (("el parquet " + str(ruta), df), (lab["file"], extra))
                   if "index" not in t.columns]
            if sin:
                raise KeyError(f"Falta la columna 'index' en: {', '.join(sin)}")
            extra = extra.drop_duplicates(["index", lab["column"]])
            if extra["index"].duplicated().any():
                raise ValueError(f"{lab['file']}: un mismo index tiene etiquetas distintas")
            origen = df[["index"]].merge(extra, on="index", how="left")
        columna = lab["column"]
        if columna not in origen.columns:
            raise KeyError(f"No existe '{columna}'. Disponibles: {list(origen.columns)}")
        if origen[columna].isna().any():
            raise ValueError(f"'{columna}': {origen[columna].isna().sum()} indicadores sin etiqueta")
        df["_" + nombre] = origen[columna].astype(str).to_numpy()

    if nivel != "ninguno":
        from normalizar_nombres import grupos_por_nombre, seleccionar_variables_representativas

        codes, resumen = grupos_por_nombre(df["indicador"], nivel=nivel)
        df["codes"] = codes
        df = seleccionar_variables_representativas(df)
        print(resumen)

    return df.reset_index(drop=True)


def similitudes(df):
    M_tau = np.corrcoef(np.vstack(df["serie"]))
    M_sigma = cosine_similarity(np.vstack(df["embedding"]))
    iu = np.triu_indices(len(df), k=1)
    sigma, tau = M_sigma[iu], M_tau[iu]
    if not (np.isfinite(sigma).all() and np.isfinite(tau).all()):
        raise ValueError("Hay NaN/inf: revise series constantes o embeddings.")
    return sigma, tau, iu


# ---------------------------------------------------------------------
# Redes y particiones
# ---------------------------------------------------------------------
def seleccionar_top_k(score, K, desempate):
    """K parejas con mayor score; empates del corte resueltos al azar (semilla fija)."""
    corte = np.partition(score, -K)[-K]
    arriba = np.flatnonzero(score > corte)
    empatados = np.flatnonzero(score == corte)
    faltan = K - arriba.size
    if faltan < empatados.size:
        empatados = empatados[np.argpartition(desempate[empatados], faltan - 1)[:faltan]]
    return np.concatenate([arriba, empatados])


def particion_completa(G, n, seed):
    """Etiqueta para cada uno de los n nodos, más descripción del gigante."""
    from build_net import consensus_communities

    componentes = sorted(nx.connected_components(G), key=len, reverse=True)
    gigante = componentes[0]
    Gc = G.subgraph(gigante).copy()

    random.seed(seed)
    np.random.seed(seed)
    comms, _ = consensus_communities(Gc)
    grupos = [{int(v) for v in nodos} for nodos in (comms or {}).values()]
    if sum(map(len, grupos)) != len(gigante) or set().union(*grupos) != set(gigante):
        raise RuntimeError("La partición no cubre exactamente el componente gigante.")

    etiquetas = np.full(n, -1)
    for k, nodos in enumerate([*grupos, *componentes[1:]]):
        etiquetas[list(nodos)] = k

    descripcion = {
        "gigante": len(gigante),
        "enlaces_gigante": Gc.number_of_edges(),
        "aislados": sum(len(x) == 1 for x in componentes),
        "n_comunidades": len(grupos),
        "modularidad": nx.community.modularity(Gc, grupos),
    }
    return etiquetas, sorted(gigante), descripcion


def pureza(y, codigos, n_cat, rng, repeticiones=200):
    """
    Proporción de nodos que pertenecen a la categoría mayoritaria de su comunidad,
    y su valor esperado al barajar las etiquetas. Las comunidades de un nodo se
    excluyen porque son puras por definición.
    """
    validos = np.bincount(y)[y] >= 2
    _, com = np.unique(y[validos], return_inverse=True)
    lab = codigos[validos]
    n_com = com.max() + 1

    def calcular(etq):
        conteo = np.bincount(com * n_cat + etq, minlength=n_com * n_cat)
        return conteo.reshape(n_com, n_cat).max(axis=1).sum() / etq.size

    azar = np.mean([calcular(rng.permutation(lab)) for _ in range(repeticiones)])
    return float(calcular(lab)), float(azar)


def medidas_etiquetas(df, y, gigante, idx, iu, rng):
    fila = {}
    for nombre in df.filter(regex="^_").columns:
        valores = df[nombre].to_numpy()
        categorias, codigos = np.unique(valores, return_inverse=True)
        k = nombre[1:]
        fila[f"ami_{k}"] = adjusted_mutual_info_score(codigos, y)
        fila[f"ami_gigante_{k}"] = adjusted_mutual_info_score(codigos[gigante], y[gigante])
        fila[f"cruce_{k}"] = float(np.mean(codigos[iu[0][idx]] != codigos[iu[1][idx]]))
        conteo = np.bincount(codigos)
        n = len(codigos)
        fila[f"azar_cruce_{k}"] = float(1 - np.sum(conteo * (conteo - 1)) / (n * (n - 1)))
        fila[f"pureza_{k}"], fila[f"azar_pureza_{k}"] = pureza(y, codigos, len(categorias), rng)
    return fila


def ejecutar(c):
    from build_net import get_components_matrix

    redes, pares, particiones = [], [], []
    rng = np.random.default_rng(c["seed"])

    for i_nivel, (nivel, codigo) in enumerate(c["levels"].items()):
        for embedding, db in c["embeddings"].items():
            df = cargar(c, db, codigo)
            n = len(df)
            sigma, tau, iu = similitudes(df)
            n_pares = sigma.size
            r_sigma, r_tau = rankdata(sigma), rankdata(tau)
            desempate = np.random.default_rng([c["seed"], i_nivel]).random(n_pares)

            for k in c["labels"]:
                conteo = df["_" + k].value_counts()
                print(f"[{nivel} | {embedding}] n={n}, {k}: {len(conteo)} categorías, "
                      f"la mayor tiene {100 * conteo.iloc[0] / n:.0f} %")
                if len(conteo) < 2 or len(conteo) == n:
                    print(f"  AVISO: {k} no es informativa.")

            for delta in c["deltas"]:
                K = int(round(n_pares * delta))
                if K < 1:
                    raise ValueError(f"δ={delta} produce K={K}")
                etiquetas_beta, gigantes = {}, {}

                for beta in c["betas"]:
                    if c["combination"] == "rank":
                        score = np.round((1 - beta) * r_sigma + beta * r_tau, 6)
                        pesos = score / n_pares
                    else:
                        score = pesos = (1 - beta) * sigma + beta * tau
                        if (score > 0).sum() < K:
                            raise ValueError(f"No hay {K} pesos positivos (β={beta}, δ={delta})")

                    idx = seleccionar_top_k(score, K, desempate)
                    M = np.zeros((n, n))
                    M[iu[0][idx], iu[1][idx]] = pesos[idx]
                    M += M.T
                    G = get_components_matrix(matriz_adyacencia=M, threshold=0.0)[0]
                    G.add_nodes_from(range(n))

                    y, gigante, descr = particion_completa(G, n, c["seed"])
                    etiquetas_beta[beta], gigantes[beta] = y, gigante

                    claves = {"embedding": embedding, "nivel": nivel, "delta": delta, "beta": beta}
                    redes.append({
                        **claves, "n_nodos": n, "enlaces": K, **descr,
                        **medidas_etiquetas(df, y, gigante, idx, iu, rng),
                    })
                    particiones.append(pd.DataFrame({
                        **claves, "indicador": df["indicador"], "particion": y,
                        "en_gigante": np.isin(np.arange(n), gigante),
                        **{k: df["_" + k] for k in c["labels"]},
                    }))
                    print(f"  δ={delta} β={beta}: gigante={len(gigante)}", flush=True)

                for a in c["betas"]:
                    for b in c["betas"]:
                        if a < b:
                            ya, yb = etiquetas_beta[a], etiquetas_beta[b]
                            pares.append({
                                "embedding": embedding, "nivel": nivel, "delta": delta,
                                "beta_a": a, "beta_b": b,
                                "ami": adjusted_mutual_info_score(ya, yb),
                                "ari": adjusted_rand_score(ya, yb),
                                "nodos_en_ambos_gigantes": len(set(gigantes[a]) & set(gigantes[b])),
                            })

    return pd.DataFrame(redes), pd.DataFrame(pares), pd.concat(particiones, ignore_index=True)


# ---------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------
def esc(x):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#")):
        x = str(x).replace(a, b)
    return x


def tabla_latex(ruta, caption, label, cabecera, filas, alineacion, larga=False):
    head = " & ".join(cabecera) + r" \\"
    cuerpo = "\n".join(" & ".join(f) + r" \\" for f in filas)
    if larga:
        tex = (f"{{\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}\n"
               f"\\begin{{longtable}}{{{alineacion}}}\n"
               f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{head}\n\\midrule\n"
               f"\\endfirsthead\n\\toprule\n{head}\n\\midrule\n\\endhead\n"
               f"{cuerpo}\n\\bottomrule\n\\end{{longtable}}\n}}\n")
    else:
        tex = (f"\\begin{{table}}[htbp]\n\\centering\\small\n\\caption{{{caption}}}\n"
               f"\\label{{{label}}}\n\\begin{{tabular}}{{{alineacion}}}\n\\toprule\n{head}\n"
               f"\\midrule\n{cuerpo}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    ruta.write_text(tex, encoding="utf-8")


def matriz_beta(pares, betas, metrica):
    M = pd.DataFrame(np.eye(len(betas)), index=betas, columns=betas)
    media = pares.groupby(["beta_a", "beta_b"])[metrica].mean()
    for a in betas:
        for b in betas:
            if a < b:
                M.loc[a, b] = M.loc[b, a] = media.loc[(a, b)]
    return M


def tabla_matriz(ruta, caption, label, pares, betas):
    ami, ari = matriz_beta(pares, betas, "ami"), matriz_beta(pares, betas, "ari")
    filas = []
    for i, a in enumerate(betas):
        celdas = [f"{a:g}"]
        for j, b in enumerate(betas):
            celdas.append("--" if i == j else f"{(ami if j > i else ari).loc[a, b]:.3f}")
        filas.append(celdas)
    tabla_latex(ruta, caption, label, [r"$\beta$"] + [f"{b:g}" for b in betas], filas,
                "l" + "c" * len(betas))


def figura_tex(archivo, caption, label):
    return (f"\\begin{{figure}}[htbp]\n\\centering\n"
            f"\\includegraphics[width=\\linewidth,height=0.8\\textheight,keepaspectratio]{{{archivo}}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n")


def guardar(fig, carpeta, nombre):
    for ext in ("pdf", "png"):
        fig.savefig(carpeta / f"{nombre}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generar_salidas(c, redes, pares, salida):
    T = TEXTOS[c["language"]]
    princ, sm = salida / "principal", salida / "suplementario"
    betas = c["betas_table"]
    n_conf = redes.groupby(CLAVES).ngroups

    # ----- Sección principal -----
    tabla_matriz(princ / "tabla_ami_beta.tex", T["mean_matrix"].format(n=n_conf),
                 f"tab:{c['prefix']}ami-beta", pares, betas)

    ext = pares[(pares.beta_a == 0) & (pares.beta_b == 1)]
    tabla_latex(
        princ / "tabla_extremos.tex", T["extremes"], f"tab:{c['prefix']}extremes",
        [T["emb"], T["lvl"], r"$\delta$", "AMI", "ARI"],
        [[r.embedding, r.nivel, f"{r.delta:g}", f"{r.ami:.3f}", f"{r.ari:.3f}"]
         for r in ext.itertuples()], "llccc")

    nombres = {k: v["name"][c["language"]] for k, v in c["labels"].items()}
    pre = c["prefix"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (k, nombre) in enumerate(nombres.items()):
        res = redes.groupby("beta")[f"ami_{k}"].agg(["mean", "min", "max"])
        ax.plot(res.index, res["mean"], "o-", color=f"C{i}", label=nombre)
        ax.fill_between(res.index, res["min"], res["max"], color=f"C{i}", alpha=.18)
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel("AMI"); ax.legend()
    guardar(fig, princ, "fig_f3_ami")

    for medida, titulo, archivo in (("cruce", T["cross"], "fig_cruces"),
                                    ("pureza", T["pur"], "fig_pureza")):
        fig, ejes = plt.subplots(1, len(nombres), figsize=(5 * len(nombres), 3.8), squeeze=False)
        for ax, (k, nombre) in zip(ejes[0], nombres.items()):
            res = redes.groupby("beta")[[f"{medida}_{k}", f"azar_{medida}_{k}"]].agg(["mean", "min", "max"])
            col, azar = f"{medida}_{k}", f"azar_{medida}_{k}"
            ax.plot(res.index, res[(col, "mean")], "o-", color="C2")
            ax.fill_between(res.index, res[(col, "min")], res[(col, "max")], color="C2", alpha=.18)
            ax.plot(res.index, res[(azar, "mean")], ":", color="0.3", label=T["rand"])
            ax.set_title(nombre); ax.set_xlabel(r"$\beta$"); ax.set_ylabel(titulo); ax.legend()
        fig.tight_layout()
        guardar(fig, princ, archivo)

    cols = lambda k: [f"ami_{k}", f"cruce_{k}", f"azar_cruce_{k}", f"pureza_{k}", f"azar_pureza_{k}"]
    seccion = "\\input{principal/tabla_ami_beta}\n\\input{principal/tabla_extremos}\n"
    for k, nombre in nombres.items():
        media = redes.groupby("beta")[cols(k)].mean()
        tabla_latex(princ / f"tabla_f3_{k}.tex", T["f3"].format(l=nombre), f"tab:{pre}f3-{k}",
                    [r"$\beta$"] + T["f3head"],
                    [[f"{b:g}"] + [f"{v:.3f}" for v in media.loc[b]] for b in betas], "lccccc")
        seccion += f"\\input{{principal/tabla_f3_{k}}}\n"
    for archivo, pie in (("fig_f3_ami", "fig_ami"), ("fig_cruces", "fig_cross"),
                         ("fig_pureza", "fig_pur")):
        seccion += figura_tex(f"principal/{archivo}.pdf", T[pie], f"fig:{pre}{archivo}")
    (princ / "seccion_5_4.tex").write_text(seccion, encoding="utf-8")

    # Frases descriptivas con las cifras (sin interpretación).
    en = c["language"] == "en"
    frases = [(f"Between the semantic and temporal partitions, AMI ranged from " if en else
               f"Entre las particiones semántica y temporal, el AMI varió de ")
              + f"{ext.ami.min():.3f} " + ("to" if en else "a") + f" {ext.ami.max():.3f}."]
    for k, nombre in nombres.items():
        m = redes.groupby("beta")[cols(k)].mean()
        for b in betas:
            a, x, ax_, pu, ap = m.loc[b]
            if en:
                frases.append(f"{nombre}, $\\beta={b:g}$: mean AMI {a:.3f}; {100*x:.1f}\\% of links "
                              f"joined different categories (random {100*ax_:.1f}\\%); purity "
                              f"{pu:.3f} (random {ap:.3f}).")
            else:
                frases.append(f"{nombre}, $\\beta={b:g}$: AMI medio {a:.3f}; el {100*x:.1f}\\% de los "
                              f"enlaces unió categorías distintas (azar {100*ax_:.1f}\\%); pureza "
                              f"{pu:.3f} (azar {ap:.3f}).")
    (princ / "cifras_para_texto.tex").write_text("\n\n".join(frases) + "\n", encoding="utf-8")

    # Mapa de calor
    M = matriz_beta(pares, c["betas"], "ami")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M.values, vmin=min(0, M.values.min()), vmax=1, cmap="viridis")
    marcas = [f"{b:g}" for b in c["betas"]]
    ax.set_xticks(range(len(marcas)), marcas); ax.set_yticks(range(len(marcas)), marcas)
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\beta$")
    fig.colorbar(im, ax=ax, label="AMI")
    guardar(fig, sm, "fig_mapa_ami")

    # ----- Material suplementario -----
    partes = []
    for i, ((e, niv, d), g) in enumerate(pares.groupby(CLAVES)):
        tabla_matriz(sm / f"matriz_{i:02d}.tex",
                     T["one_matrix"].format(c=f"{e}, {niv}, $\\delta={d:g}$"),
                     f"tab:{c['prefix']}sm-ami-{i}", g, betas)
        partes.append(f"\\input{{suplementario/matriz_{i:02d}}}\n")
        if (i + 1) % 4 == 0:
            partes.append("\\clearpage\n")

    sel = redes[redes.beta.isin(betas)].sort_values(CLAVES + ["beta"])
    base = [T["emb"], T["lvl"], r"$\delta$", r"$\beta$"]
    ini = lambda r: [r["embedding"], r["nivel"], f"{r['delta']:g}", f"{r['beta']:g}"]
    tabla_latex(sm / "tabla_descripcion.tex", T["descr"], f"tab:{c['prefix']}sm-networks", base + T["head"],
                [ini(r) + [str(r["n_nodos"]), str(r["gigante"]), str(r["enlaces_gigante"]),
                           str(r["aislados"]), str(r["n_comunidades"]), f"{r['modularidad']:.3f}"]
                 for _, r in sel.iterrows()], "llcccccccc", larga=True)
    entradas_f3 = ""
    for k, nombre in nombres.items():
        tabla_latex(sm / f"tabla_f3_{k}.tex", T["f3cfg"].format(l=nombre), f"tab:{pre}sm-f3-{k}",
                    base + T["f3head"],
                    [ini(f) + [f"{f[x]:.3f}" for x in cols(k)] for _, f in sel.iterrows()],
                    "llccccccc", larga=True)
        entradas_f3 += f"\\input{{suplementario/tabla_f3_{k}}}\n"

    (sm / "sm.tex").write_text(
        "".join(partes) + "\\clearpage\n\\input{suplementario/tabla_descripcion}\n"
        + entradas_f3
        + figura_tex("suplementario/fig_mapa_ami.pdf", T["fig_heat"], f"fig:{pre}sm-heat"),
        encoding="utf-8")

    (salida / "vista_previa.tex").write_text(
        "\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}\n"
        "\\usepackage[margin=2cm]{geometry}\n\\usepackage{booktabs,longtable,graphicx}\n"
        "\\begin{document}\n\\input{principal/seccion_5_4}\n\\clearpage\n"
        "\\input{principal/cifras_para_texto}\n\\clearpage\n\\input{suplementario/sm}\n"
        "\\end{document}\n", encoding="utf-8")


def correr(cfg: DictConfig):
    c = leer_config(cfg)
    salida = Path(c["output_dir"])
    for sub in ("principal", "suplementario", "datos"):
        (salida / sub).mkdir(parents=True, exist_ok=True)

    redes, pares, particiones = ejecutar(c)
    redes.to_csv(salida / "datos" / "redes.csv", index=False)
    pares.to_csv(salida / "datos" / "ami_ari_entre_beta.csv", index=False)
    particiones.to_csv(salida / "datos" / "particiones.csv", index=False)
    (salida / "datos" / "configuracion.json").write_text(
        json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")

    generar_salidas(c, redes, pares, salida)

    if c["use_mlflow"]:
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        import mlflow

        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment(c["experiment_name"])
        with mlflow.start_run(run_name=c["experiment_name"]):
            mlflow.log_params({k: str(v) for k, v in c.items()})
            mlflow.log_artifacts(str(salida))

    print(f"\nResultados en: {salida.resolve()}")


@hydra.main(config_path="configs", config_name="config_v5", version_base=None)
def main(cfg: DictConfig):
    correr(cfg)


if __name__ == "__main__":
    main()
