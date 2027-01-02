"""Cruce por nombre entre los parquet y una tabla con nombres 'Nombre_NNN_FUENTE'."""
import re
import sys
from pathlib import Path

import pandas as pd

from normalizar_nombres import canonico

RE_SUF = re.compile(r"_(\d+)(?:_[A-Z][A-Z0-9_\-]*)?\s*$")


def leer(ruta):
    ext = Path(ruta).suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(ruta)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(ruta)
    return pd.read_csv(ruta)


def limpio(nombre):
    return canonico(RE_SUF.sub("", str(nombre)))[0]


def cruzar(tabla, parquets, columnas, salida, fallos):
    """
    tabla: DataFrame con `original` y las columnas de etiqueta. Solo escribe `salida`
    si TODOS los indicadores tienen un único valor posible. El número no se usa.
    """
    Path(salida).unlink(missing_ok=True)  # no dejar un resultado anterior erróneo

    nuevo = pd.concat(
        [pd.read_parquet(r, columns=["index", "indicador"]) for r in parquets],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)
    if nuevo["index"].duplicated().any():
        sys.exit("Los parquet no coinciden: un mismo index nombra indicadores distintos.")

    grupos = {k: g for k, g in tabla.groupby(tabla["original"].map(limpio))}
    filas = []
    for _, r in nuevo.iterrows():
        g = grupos.get(limpio(r["indicador"]))
        fila = {"index": r["index"], "indicador": r["indicador"], "motivo": ""}
        if g is None:
            fila["motivo"] = "nombre no encontrado"
        elif len(g[columnas].drop_duplicates()) > 1:
            fila["motivo"] = "nombre repetido con etiquetas distintas"
            fila["candidatos"] = " || ".join(g["original"].head(4))
        else:
            fila.update(g.iloc[0][columnas].to_dict())
        filas.append(fila)
    cruce = pd.DataFrame(filas)

    malos = cruce[cruce["motivo"] != ""]
    print(f"Emparejados por nombre: {len(cruce) - len(malos)} de {len(cruce)}")
    if len(malos):
        malos.to_csv(fallos, index=False)
        print(malos["motivo"].value_counts().to_string())
        print("Ejemplos:\n" + malos[["indicador", "motivo"]].head(8).to_string(index=False))
        sys.exit(f"No se escribieron etiquetas. Revise {fallos}.")

    Path(salida).parent.mkdir(exist_ok=True)
    cruce[["index", "indicador", *columnas]].to_csv(salida, index=False)
    print(f"Escrito {salida}")
    for c in columnas:
        print(f"\n{c}: {cruce[c].nunique()} categorías")
        print(cruce[c].value_counts().head(15).to_string())
