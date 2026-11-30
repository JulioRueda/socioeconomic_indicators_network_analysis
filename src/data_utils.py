import pandas as pd 
import numpy as np 
import networkx as nx
import warnings
import unicodedata


class SeriesIndicadores:
    """
    Contenedor de series asociadas a indicadores.

    Parámetros
    ----------
    df : pd.DataFrame
        Debe contener las columnas:
        - 'indicador': valores textuales.
        - 'serie': arrays (o listas) numéricos, todos de la misma longitud.
        Cualquier otra columna (p. ej. 'embedding') se conserva.
    """

    COLUMNAS_REQUERIDAS = ("indicador", "serie")

    def __init__(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df debe ser un pd.DataFrame")

        faltantes = [c for c in self.COLUMNAS_REQUERIDAS if c not in df.columns]
        if faltantes:
            raise ValueError(f"Faltan las columnas requeridas: {faltantes}")

        if df["serie"].map(len).nunique() > 1:
            raise ValueError("Todas las series deben tener la misma longitud")

        self.df = df.copy()
        self.df["serie"] = self.df["serie"].map(lambda s: np.asarray(s, dtype=float))

    # ------------------------------------------------------------------
    # Propiedades
    # ------------------------------------------------------------------
    @property
    def matriz(self) -> pd.DataFrame:
        """DataFrame con una fila por indicador y una columna por posición de la serie."""
        return pd.DataFrame(np.vstack(self.df["serie"].values), index=self.df.index)

    @property
    def indicadores(self) -> pd.Series:
        return self.df["indicador"]

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"SeriesIndicadores(n_indicadores={len(self)}, longitud_serie={self.matriz.shape[1]})"

    # ------------------------------------------------------------------
    # Validación
    # ------------------------------------------------------------------
    @staticmethod
    def _validar_umbral(n: float) -> None:
        if not 0 <= n <= 100:
            raise ValueError("El umbral debe estar entre 0 y 100")

    # ------------------------------------------------------------------
    # Limpieza
    # ------------------------------------------------------------------
    def eliminar_columnas_nulas(self, n: float) -> "SeriesIndicadores":
        """Elimina posiciones de la serie cuyo % de nulos es >= n."""
        self._validar_umbral(n)
        m = self.matriz
        a_conservar = m.columns[m.isna().mean() * 100 < n]
        return self._desde_matriz(m[a_conservar])

    def eliminar_filas_nulas(self, n: float) -> "SeriesIndicadores":
        """Elimina indicadores cuya serie tiene % de nulos >= n."""
        self._validar_umbral(n)
        m = self.matriz
        a_conservar = m.index[m.isna().mean(axis=1) * 100 < n]
        return self._desde_matriz(m.loc[a_conservar])

    def limpiar_valores_nulos(self, min_fila: float, min_columna: float) -> "SeriesIndicadores":
        """Elimina primero columnas y luego filas, según los umbrales dados."""
        return self.eliminar_columnas_nulas(min_columna).eliminar_filas_nulas(min_fila)

    # ------------------------------------------------------------------
    # Auxiliares
    # ------------------------------------------------------------------
    def _desde_matriz(self, matriz: pd.DataFrame) -> "SeriesIndicadores":
        """Construye una nueva instancia a partir de una matriz ya filtrada,
        conservando las demás columnas alineadas por índice."""
        nuevo_df = self.df.loc[matriz.index].copy()
        nuevo_df["serie"] = list(matriz.values)
        return SeriesIndicadores(nuevo_df)

    def to_frame(self) -> pd.DataFrame:
        """Devuelve una copia del DataFrame interno."""
        return self.df.copy()
    # ------------------------------------------------------------------
    # Reporte
    # ------------------------------------------------------------------
    def reporte(self, imprimir: bool = True) -> dict:
        """
        Resume la forma final de los datos y la distribución de nulos.

        Parámetros
        ----------
        imprimir : bool
            Si es True, imprime el reporte en consola.

        Retorna
        -------
        dict con las claves:
            - 'n_filas': cantidad de indicadores.
            - 'n_columnas': longitud de las series.
            - 'total_nulos': cantidad total de valores nulos.
            - 'pct_nulos_total': porcentaje global de nulos.
            - 'nulos_por_fila': pd.Series (cantidad de nulos por indicador).
            - 'nulos_por_columna': pd.Series (cantidad de nulos por posición).
            - 'pct_nulos_por_fila': pd.Series (porcentaje por indicador).
            - 'pct_nulos_por_columna': pd.Series (porcentaje por posición).
            - 'describe_pct_filas': estadísticos del % de nulos por fila.
            - 'describe_pct_columnas': estadísticos del % de nulos por columna.
        """
        m = self.matriz
        n_filas, n_columnas = m.shape

        nulos_fila = m.isna().sum(axis=1)
        nulos_col = m.isna().sum(axis=0)
        pct_fila = nulos_fila / n_columnas * 100 if n_columnas else nulos_fila * 0.0
        pct_col = nulos_col / n_filas * 100 if n_filas else nulos_col * 0.0

        total_nulos = int(nulos_fila.sum())
        total_celdas = n_filas * n_columnas

        resultado = {
            "n_filas": n_filas,
            "n_columnas": n_columnas,
            "total_nulos": total_nulos,
            "pct_nulos_total": total_nulos / total_celdas * 100 if total_celdas else 0.0,
            "nulos_por_fila": nulos_fila,
            "nulos_por_columna": nulos_col,
            "pct_nulos_por_fila": pct_fila,
            "pct_nulos_por_columna": pct_col,
            "describe_pct_filas": pct_fila.describe(),
            "describe_pct_columnas": pct_col.describe(),
        }

        if imprimir:
            print("=" * 50)
            print("REPORTE DE SERIES")
            print("=" * 50)
            print(f"Filas (indicadores)      : {n_filas}")
            print(f"Columnas (long. serie)   : {n_columnas}")
            print(f"Total de nulos           : {total_nulos} "
                  f"({resultado['pct_nulos_total']:.2f}% de {total_celdas} celdas)")
            print("\nFilas sin nulos          :", int((nulos_fila == 0).sum()))
            print("Columnas sin nulos       :", int((nulos_col == 0).sum()))
            print("\n% de nulos por FILA:")
            print(resultado["describe_pct_filas"].round(2).to_string())
            print("\n% de nulos por COLUMNA:")
            print(resultado["describe_pct_columnas"].round(2).to_string())

        return resultado
