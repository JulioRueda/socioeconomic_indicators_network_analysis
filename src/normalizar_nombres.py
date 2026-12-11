"""
Normalización de nombres de indicadores con formato 'Nombre_NNN_FUENTE'.

Define familias de indicadores en niveles de agrupación progresivos (cada nivel
contiene al anterior):

    exacto          mismo nombre tras limpieza técnica (sufijo, mojibake, acentos, sinónimos)
    unidad          + sin unidades / moneda / base de precios entre paréntesis
    transformacion  + sin paréntesis restantes ni términos de transformación
                      (var. %, % del PIB, estructura porcentual, precios constantes...)
    plantilla       + slots de plantilla (departamento, sexo, país, edad, quintil, moneda,
                      estadístico WGI, agencia ONU, donante CAD, carrera)
    tabla           primer segmento de la ruta 'A - B - C' (familia amplia de BCRP)

Uso:
    from normalizar_nombres import grupos_por_nombre, fuente_desde_nombre
    codes, resumen = grupos_por_nombre(df["nombre"], nivel="plantilla")

    python normalizar_nombres.py datos.parquet nombre     # tabla de diagnóstico por nivel
"""
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

NIVELES = ("exacto", "unidad", "transformacion", "plantilla", "tabla")

# ---------------------------------------------------------------------------
# 1. Limpieza técnica
# ---------------------------------------------------------------------------
_RE_SUFIJO = re.compile(r"_(\d+)_([A-Z][A-Z0-9_\-]*)\s*$")


def quitar_sufijo(nombre):
    """'PIB (US$)_685_BANCO-MUNDIAL' -> ('PIB (US$)', 'BANCO-MUNDIAL')."""
    s = str(nombre)
    m = _RE_SUFIJO.search(s)
    if m:
        return s[: m.start()], m.group(2)
    return s, None


def _a_bytes(s):
    out = bytearray()
    for ch in s:
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            if ord(ch) < 256:           # 0x81, 0x8D, 0x8F, 0x90, 0x9D no existen en cp1252
                out.append(ord(ch))
            else:
                raise
    return bytes(out)


_TABLA_MOJIBAKE = {
    "Ã¡": "á", "Ã©": "é", "Ã­": "í", "Ã³": "ó", "Ãº": "ú", "Ã±": "ñ", "Ã¼": "ü",
    "Ã\x81": "Á", "Ã‰": "É", "Ã\x8d": "Í", "Ã“": "Ó", "Ãš": "Ú", "Ã‘": "Ñ",
    "Â\xa0": " ", "Â": "",
}


def arreglar_mojibake(s):
    """UTF-8 mal decodificado como cp1252/latin-1 ('matrÃ­cula' -> 'matrícula').
    No puede recuperar caracteres que ya se perdieron ('pblicos', 'das')."""
    if "Ã" not in s and "Â" not in s:
        return s
    try:
        return _a_bytes(s).decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    for k, v in _TABLA_MOJIBAKE.items():
        s = s.replace(k, v)
    s = re.sub(r"Ã(?=n)", "Í", s)        # 'Ãndice' (Í con el byte final perdido)
    s = re.sub(r"Ã(?=[rf])", "Á", s)     # 'Ãrea', 'Ãfrica'
    return s.replace("Ã", "")


def _sin_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# Sinónimos, typos y variantes (se aplican sobre minúsculas sin acentos). Ampliar con cuidado.
_SINONIMOS = [
    (r"\bgross domestic product\b|\bproducto bruto interno\b|\bproducto interno bruto\b", "pib"),
    (r"\b(pbi|gdp)\b", "pib"),
    (r"\bcurrent prices\b|\bprecios corrientes\b", "precios actuales"),
    (r"\bconstant prices\b", "precios constantes"),
    (r"\bmill\.?(?=\s|\))", "millones"),
    (r"\bppp\b", "ppa"),
    (r"\baod\b", "oda"),
    (r"\binb\b", "gni"),
    (r"\blcu\b", "umn"),
    (r"\bgobiernos\b", "gobierno"),
    (r"\bregionales\b", "regional"),
    (r"\blocales\b", "local"),
    (r"tranferencias", "transferencias"),
    (r"porcenctual", "porcentual"),
    (r"porcentraje", "porcentaje"),
    (r"financiamineto", "financiamiento"),
    (r"mateles", "metales"),
    (r"\bhombes\b", "hombres"),
    (r"pulbico|pulico", "publico"),
]


def _compactar(s):
    s = re.sub(r"\s+", " ", s).strip()
    partes = [p.strip(" .,:;-") for p in s.split(" - ")]
    return " - ".join(p for p in partes if p)


def canonico(nombre):
    """Devuelve (texto canónico, fuente)."""
    base, fuente = quitar_sufijo(nombre)
    s = arreglar_mojibake(base)
    s = s.replace("\u00a0", " ").replace("\u00ad", "")
    s = _sin_acentos(s).lower()
    for pat, rep in _SINONIMOS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"[^a-z0-9%$/()=.,:;\-\[\] ]", " ", s)
    return _compactar(s), fuente


# ---------------------------------------------------------------------------
# 2. Niveles de agrupación
# ---------------------------------------------------------------------------
_RE_PAREN = re.compile(r"\([^()]*\)")
_RE_UNIDAD = re.compile(
    r"millones|miles|\bmill\b|us\$|\bs/|soles|dolares|\bumn\b|moneda|\bkg\b|\btm\b|\bkt\b|"
    r"\bgwh\b|\bkwh\b|\w+\.f\b|toneladas|barriles|onzas|libras|pies|metros|kilometros|"
    r"hectareas|litros|precios|\bppa\b|internacional|\busd\b|\bunidades\b|\bnumero\b|"
    r"\bpersonas\b|\bhabitantes\b|\bdias\b|\bhoras\b|\banos\b|descontinuada"
)
_RE_TRANSF = re.compile(
    r"\b(variaciones? porcentual(?:es)?(?: reales| nominales)?|"
    r"estructura porcentual(?: nominal)?|var\.?\s*%?(?: anual| 12 meses)?|"
    r"precios (?:constantes|actuales)(?: de \d{4})?)\b"
)


def _quitar_parentesis(s, solo_unidad):
    def f(m):
        if solo_unidad and not _RE_UNIDAD.search(m.group(0)):
            return m.group(0)
        return " "
    return _compactar(_RE_PAREN.sub(f, s))


def nivel_unidad(s):
    return _quitar_parentesis(s, solo_unidad=True)


def nivel_transformacion(s):
    s = _quitar_parentesis(s, solo_unidad=False)
    return _compactar(_RE_TRANSF.sub(" ", s))


_DEPS = ("lima metropolitana|lima provincias|lima y callao|amazonas|ancash|apurimac|arequipa|"
         "ayacucho|cajamarca|callao|cusco|huancavelica|huanuco|ica|junin|la libertad|lambayeque|"
         "lima|loreto|madre de dios|moquegua|pasco|piura|puno|san martin|tacna|tumbes|ucayali")
_PAISES = ("estados unidos|reino unido|gran bretana|corea del sur|republica de corea|"
           "republica dominicana|republica eslovaca|republica checa|paises bajos|nueva zelanda|"
           "costa rica|otros paises del asia|instituciones de la union europea|venezuela|china|"
           "bolivia|argentina|chile|brasil|colombia|ecuador|espana|alemania|italia|francia|japon|"
           "mexico|canada|cuba|india|suiza|uruguay|rusia|belgica|australia|paraguay|israel|panama|"
           "austria|eslovenia|noruega|finlandia|portugal|grecia|irlanda|luxemburgo|islandia|suecia|"
           "polonia|dinamarca|hungria|eua|usa|uk")
_MONEDAS = ("dolar americano|dolar canadiense|euro|yen|real brasileno|libra esterlina|"
            "peso chileno|peso mexicano|peso argentino|canasta")
_WGI = ("voice and accountability|regulatory quality|rule of law|"
        "political stability and absence of violence/terrorism|government effectiveness|"
        "control of corruption")

_PLANTILLAS = [
    (r"\bedad \d{1,2}-\d{1,2}\b", "edad {edad}"),
    (r"\b\d{1,2}\s*(?:a|y)\s*\d{1,2}\s*anos\b", "{edad}"),
    (r"\b\d{1,2}\s*anos(?: de edad)?(?: en adelante| y mas)\b", "{edad}"),
    (r"\bages? \d+-\d+( years)?\b", "{edad}"),
    (r"\b(?:primer|segundo|tercer|cuarto|quinto)\s+quintil\w*|\bquintil mas (?:rico|pobre)\b",
     "{quintil}"),
    (r"\b(?:varones|varon|hombres|hombre|mujeres|mujer|femenino|femenina|masculino|"
     r"masculina|male|female)\b", "{sexo}"),
    (rf"\b(?:{_PAISES})\b", "{pais}"),
    (rf"\b(?:{_DEPS})\b", "{dep}"),
    (rf"\b(?:{_MONEDAS})\b", "{moneda}"),
    (rf"^({_WGI}):\s*.*$", r"\1: {stat}"),
    (r"^(?:flujos oficiales netos [^,]*naciones unidas|flujos oficiales netos de organismos "
     r"de la onu|net official flows from un agencies),\s*[^,]+$", "flujos oficiales netos onu, {agencia}"),
    (r"^(?:flujos (?:netos )?de ayuda bilateral neta de donantes del [^,]*|net bilateral aid "
     r"flows from dac donors),\s*[^,]+$", "ayuda bilateral neta cad, {donante}"),
    (r"\bal menos [^,]+,", "al menos {nivel},"),
    (r"^[^-]+-tasa que estudio o estudia ", "{carrera}-tasa que estudio o estudia "),
    (r"^otros-", "{pais}-"),
]


def nivel_plantilla(s):
    for pat, rep in _PLANTILLAS:
        s = re.sub(pat, rep, s)
    return _compactar(s)


def clave_grupo(nombre, nivel="exacto"):
    """Clave de agrupación del nombre en el nivel pedido."""
    assert nivel in NIVELES, f"nivel inválido: {nivel}"
    s, _ = canonico(nombre)
    if nivel == "exacto":
        return s
    if nivel == "tabla":
        partes = s.split(" - ")
        if len(partes) == 1:
            return nivel_plantilla(nivel_transformacion(nivel_unidad(s)))
        return nivel_plantilla(nivel_transformacion(nivel_unidad(partes[0])))
    s = nivel_unidad(s)
    if nivel == "unidad":
        return s
    s = nivel_transformacion(s)
    if nivel == "transformacion":
        return s
    return nivel_plantilla(s)


def fuente_desde_nombre(nombres):
    """Fuente de cada indicador a partir del sufijo '_NNN_FUENTE' (None si no hay)."""
    return np.array([quitar_sufijo(n)[1] or "SIN_FUENTE" for n in nombres])


def grupos_por_nombre(nombres, nivel="exacto"):
    """(códigos de grupo por fila, DataFrame resumen ordenado por tamaño)."""
    claves = pd.Series([clave_grupo(n, nivel) for n in nombres])
    codes, uniques = pd.factorize(claves)
    tam = pd.Series(codes).value_counts()
    resumen = pd.DataFrame({"clave": uniques[tam.index], "tamano": tam.values})
    return codes, resumen


def pares_excluidos(codes):
    """Número de pares (i<j) del mismo grupo."""
    n = pd.Series(codes).value_counts().to_numpy(dtype=np.int64)
    return int((n * (n - 1) // 2).sum())



def seleccionar_variables_representativas(
    df,
    col_code="codes",
    col_nombre="indicador",
    col_serie="serie",
    col_estacionariedad="estacionariedad",
    col_diferenciada="diferenciada",
    pesos=None
):
    """
    Selecciona una variable representativa por cada grupo (code).

    Criterios:
    1. Estacionariedad.
    2. No necesitar diferenciación.
    3. Menor cantidad de valores faltantes.
    4. Mayor variabilidad de la serie.

    Devuelve un DataFrame con una fila por code.
    """

    df = df.copy()

    if pesos is None:
        pesos = {
            "estacionaria": 4,
            "no_diferenciada": 3,
            "datos_completos": 2,
            "variabilidad": 1
        }

    def calcular_puntaje(row):

        score = 0

        # 1. Preferir series estacionarias
        if str(row[col_estacionariedad]).lower() == "estacionaria":
            score += pesos["estacionaria"]

        # 2. Preferir series que no necesitan diferenciación
        if row[col_diferenciada] == False:
            score += pesos["no_diferenciada"]

        # 3. Evaluar disponibilidad y variabilidad
        serie = row[col_serie]

        if isinstance(serie, (list, np.ndarray, pd.Series)):
            serie = pd.to_numeric(
                pd.Series(serie), errors="coerce"
            ).dropna()

            if len(serie) > 0:
                # Proporción de datos válidos
                total = len(row[col_serie])
                proporcion = len(serie) / total if total > 0 else 0

                score += pesos["datos_completos"] * proporcion

                # Variabilidad de la serie
                cv = serie.std() / (abs(serie.mean()) + 1e-8)

                # Evitar que valores extremos dominen el puntaje
                score += pesos["variabilidad"] * np.tanh(abs(cv))

        return score

    # Calcular puntaje de cada variable
    df["score_representatividad"] = df.apply(
        calcular_puntaje, axis=1
    )

    # Seleccionar la variable con mayor puntaje por code
    indices = (
        df.groupby(col_code)["score_representatividad"]
        .idxmax()
    )

    resultado = df.loc[indices].copy()

    # Eliminar columna auxiliar
    resultado = resultado.drop(
        columns=["score_representatividad"]
    )

    return resultado.reset_index(drop=True)



if __name__ == "__main__":
    ruta, col = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(ruta) if ruta.endswith(".parquet") else pd.read_csv(ruta)
    nombres = df[col].astype(str).to_numpy()
    n = len(nombres)
    print(f"{n} indicadores, {n * (n - 1) // 2} pares")
    for nivel in NIVELES:
        codes, resumen = grupos_por_nombre(nombres, nivel)
        print(f"{nivel:15s} grupos={len(resumen):5d}  mayor={resumen.tamano.iloc[0]:4d}  "
              f"pares_excluidos={pares_excluidos(codes)}")
    print("\nFuentes:", pd.Series(fuente_desde_nombre(nombres)).value_counts().to_dict())
