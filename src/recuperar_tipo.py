"""
Recupera TIPO para cada indicador. La tabla de clasificación tiene las columnas
`Indicador` y `Tipo`, y el índice va dentro del nombre (p. ej. 'PIB_685_BCRP').

    python recuperar_tipo.py <tabla_tipo> \
        data/processed/test_of_integration_SERIES_EMB.parquet \
        data/processed/test_of_integration_bge_SERIES_EMB.parquet

Cruza el número del nombre con la columna `index` de los parquet. Escribe
data/tipo_v5.csv (index, indicador, tipo). No escribe nada si algún indicador
queda sin tipo o con dos tipos.
"""
import re
import sys
from pathlib import Path

import pandas as pd

# número del final del nombre, con o sin fuente detrás
RE_INDICE = re.compile(r"_(\d+)(?:_[A-Z][A-Z0-9_\-]*)?\s*$")


def leer(ruta):
    ext = Path(ruta).suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(ruta)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(ruta)
    return pd.read_csv(ruta)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tabla = leer(sys.argv[1])
    columnas = {c.lower().strip(): c for c in tabla.columns}
    if not {"indicador", "tipo"} <= set(columnas):
        sys.exit(f"Se necesitan las columnas Indicador y Tipo. Hay: {list(tabla.columns)}")

    nombres = tabla[columnas["indicador"]].astype(str)
    tipos = pd.DataFrame({
        "index": pd.to_numeric(nombres.str.extract(RE_INDICE)[0], errors="coerce"),
        "nombre_tabla": nombres,
        "tipo": tabla[columnas["tipo"]].astype("string").str.strip().str.upper(),
    })
    sin = tipos["index"].isna()
    if sin.all():
        sys.exit("Ningún nombre termina en '_NNN' o '_NNN_FUENTE'. Ejemplos:\n"
                 + "\n".join(nombres.head(5)))
    print(f"Filas de la tabla sin índice en el nombre: {sin.sum()} de {len(tipos)}")
    tipos = tipos[~sin].drop_duplicates(["index", "tipo"])

    nuevo = pd.concat(
        [pd.read_parquet(r, columns=["index", "indicador"]) for r in sys.argv[2:]],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)
    if nuevo["index"].duplicated().any():
        sys.exit("Los parquet no coinciden: un mismo index nombra indicadores distintos.")

    # El `index` de los parquet es el número del nombre. Los textos no se comparan:
    # en los parquet están tratados.
    repetidos = tipos.loc[tipos["index"].duplicated(), "index"]
    cruce = nuevo.merge(tipos.drop_duplicates("index"), on="index", how="left")

    motivo = pd.Series("", index=cruce.index)
    motivo[cruce["tipo"].isna() | (cruce["tipo"] == "")] = "sin tipo"
    motivo[cruce["index"].isin(set(repetidos))] = "dos tipos distintos"
    if (motivo != "").any():
        cruce.assign(motivo=motivo)[motivo != ""].to_csv("tipo_no_emparejados.csv", index=False)
        print(motivo[motivo != ""].value_counts().to_string())
        sys.exit("No se escribió nada. Revise tipo_no_emparejados.csv.")

    salida = Path("data/tipo_v5.csv")
    salida.parent.mkdir(exist_ok=True)
    cruce[["index", "indicador", "tipo"]].to_csv(salida, index=False)
    print(f"Escrito {salida}: {len(cruce)} indicadores\n")
    print(cruce["tipo"].value_counts().to_string())
    print("\nMuestra para revisar a ojo (parquet | tabla):")
    for _, r in cruce.sample(min(5, len(cruce)), random_state=1).iterrows():
        print(f"{r['index']}: {r['indicador']}  |  {r['nombre_tabla']}")


if __name__ == "__main__":
    main()
