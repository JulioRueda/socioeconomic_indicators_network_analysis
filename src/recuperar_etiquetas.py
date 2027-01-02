"""
python recuperar_etiquetas.py <archivo con nombres 'Nombre_NNN_FUENTE'> <parquet_jina> <parquet_bge>

El archivo de origen tiene una columna `index` y los nombres con la fuente. Se
cruza su `index` con el `index` de los parquet (el NNN del nombre no se usa) y se
escribe data/etiquetas_v5.csv (index, indicador, fuente, familia).
"""
import sys
from pathlib import Path

import pandas as pd

from cruce_nombres import leer, limpio
from normalizar_nombres import clave_grupo, quitar_sufijo

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    viejo = leer(sys.argv[1])
    if "index" not in viejo.columns:
        sys.exit(f"El origen no tiene columna 'index'. Columnas: {list(viejo.columns)[:30]}")

    # Columna de nombres: la que más valores terminados en '_NNN_FUENTE' tiene.
    n_suf = lambda v: sum(quitar_sufijo(x)[1] is not None for x in v)
    conteos = {c: n_suf(viejo[c].astype(str)) for c in viejo.columns if c != "index"}
    mejor = max(conteos, key=conteos.get)
    if not conteos[mejor]:
        sys.exit(f"Ninguna columna tiene nombres 'Nombre_NNN_FUENTE'. Columnas: {list(viejo.columns)[:30]}")

    t = pd.DataFrame({
        "index": pd.to_numeric(viejo["index"], errors="coerce"),
        "original": viejo[mejor].astype(str),
    }).dropna(subset=["index"]).drop_duplicates()
    t = t[t["original"].map(lambda x: quitar_sufijo(x)[1] is not None)]
    if t["index"].duplicated().any():
        sys.exit("El origen tiene un mismo index con nombres distintos:\n"
                 + t[t["index"].duplicated(keep=False)].head(10).to_string(index=False))

    nuevo = pd.concat(
        [pd.read_parquet(r, columns=["index", "indicador"]) for r in sys.argv[2:]],
        ignore_index=True,
    ).drop_duplicates("index")
    c = nuevo.merge(t, on="index", how="left")
    if c["original"].isna().any():
        sys.exit(f"{c.original.isna().sum()} index sin nombre con fuente en el origen: "
                 f"{c.loc[c.original.isna(), 'index'].head(10).tolist()}")

    c["fuente"] = c["original"].map(lambda x: quitar_sufijo(x)[1])
    c["familia"] = c["original"].map(lambda x: clave_grupo(x, "tabla"))
    salida = Path("data/etiquetas_v5.csv")
    salida.parent.mkdir(exist_ok=True)
    c[["index", "indicador", "fuente", "familia"]].to_csv(salida, index=False)
    print(f"Escrito {salida}: {len(c)} indicadores")
    print(c["fuente"].value_counts().to_string())

    # Solo informa: permite ver si el archivo usa los mismos index que los parquet.
    igual = c["indicador"].map(limpio) == c["original"].map(limpio)
    print(f"\nNombres iguales en parquet y archivo: {igual.sum()} de {len(c)}")
    if not igual.all():
        print("Revise estos ejemplos (index: parquet | archivo):")
        for _, r in c[~igual].head(5).iterrows():
            print(f"{r['index']}: {r['indicador']}  |  {r['original']}")
