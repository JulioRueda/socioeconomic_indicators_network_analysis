
from abc import ABC, abstractmethod
import pandas as pd
import logging


import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

# complemento de loggings en el main_preprocessing.py
logger = logging.getLogger(__name__)

#GENERAL CLASS
class StationaryStep(ABC):
    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        ... 
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        before = df.shape
        logger.info("%s: inicio %s", type(self).__name__, before)
        result = self.transform(df)
        logger.info("%s: fin %s -> %s", type(self).__name__, before, result.shape)
        return result
#END GENERAL

#FACTORY
class ADF_KPSS(StationaryStep):
    def clasificar_serie(self, serie: np.ndarray, alpha: float = 0.05,
                     tendencia: bool = False, errores: str = "raise"):
        """
        Clasifica una serie de tiempo como 'estacionaria' o 'no estacionaria'
        combinando las pruebas ADF y KPSS.

        ADF : H0 = hay raíz unitaria (no estacionaria).
        KPSS: H0 = la serie es estacionaria.

        Regla de decisión:
            ADF rechaza H0  y KPSS no rechaza H0 -> 'estacionaria'
            ADF no rechaza  y KPSS rechaza H0     -> 'no estacionaria'
            Ambas rechazan (estacionaria en torno a una tendencia, o
                diferencia-estacionaria)          -> 'no estacionaria'
            Ninguna rechaza (evidencia insuficiente, caso ambiguo)
                                                -> 'no estacionaria'
                                                    (criterio conservador)

        Parámetros
        ----------
        serie : np.ndarray
            Serie de tiempo unidimensional.
        alpha : float
            Nivel de significancia para ambas pruebas.
        tendencia : bool
            Si es True, incluye constante y tendencia en ambas pruebas
            ('ct'); si es False, solo constante ('c').
        errores : str
            Qué hacer si la serie es demasiado corta o constante:
            'raise' lanza ValueError; 'coerce' retorna np.nan.

        Retorna
        -------
        str : 'estacionaria' o 'no estacionaria' (np.nan si errores='coerce'
            y la serie no es evaluable)
        """
        serie = np.asarray(serie, dtype=float).ravel()
        serie = serie[np.isfinite(serie)]

        motivo = None
        if serie.size < 10:
            motivo = "La serie es demasiado corta para aplicar las pruebas."
        elif np.all(serie == serie[0]):
            motivo = "La serie es constante; las pruebas no son aplicables."

        if motivo is not None:
            if errores == "coerce":
                return np.nan
            raise ValueError(motivo)

        regresion = "ct" if tendencia else "c"

        # ADF: p < alpha -> rechaza raíz unitaria
        p_adf = adfuller(serie, regression=regresion, autolag="AIC")[1]
        adf_rechaza = p_adf < alpha

        # KPSS: p < alpha -> rechaza estacionariedad
        # (statsmodels trunca el p-valor a [0.01, 0.10] y avisa; se silencia)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            p_kpss = kpss(serie, regression=regresion, nlags="auto")[1]
        kpss_rechaza = p_kpss < alpha

        if adf_rechaza and not kpss_rechaza:
            return "estacionaria"
        return "no estacionaria"
    def transform(self, df):
        df = df.copy()
        
        def es_constante(a, rtol=1e-10):
            a = np.asarray(a, dtype=float)
            return np.ptp(a) <= rtol * max(1.0, np.abs(a).mean())
        mask_constante = df["serie"].apply(es_constante)
        # Limpiar series constantes
        mask_constante = df["serie"].apply(lambda a: np.all(a == a[0]))
        df_limpio = df[~mask_constante].reset_index(drop=True)
        print(f"Eliminadas: {mask_constante.sum()} de {len(df)}")
        #end Limpiar series constantes
        
        df_limpio['estacionariedad'] = df_limpio.serie.apply(self.clasificar_serie, errores='coerce')
        return df_limpio

class DIFF_CLASSIFICATION(StationaryStep):
  def clasificar_indicador_mejorado(self, row):
    nombre = row['indicador']
    tiene_negativos = row['validacion_signo']
    
    if not isinstance(nombre, str):
        return np.nan
    nombre_lower = nombre.lower()
    
    # Palabras clave explícitas de tasas, porcentajes, inflaciones, o variaciones de volumen
    tasa_keywords = ['tasa', 'rate', 'porcentaje', 'percentage', 'variación', 'variacion', 'change', '%', 'inflation', 'volume of']
    # Palabras clave de balances/saldos/flujos netos
    negativa_keywords = ['balance', 'saldo', 'déficit', 'deficit', 'superávit', 'superavit', 'neto', 'net', 'posición', 'posicion', 'estimate']
    
    # Regla 1: Si tiene palabras explícitas de tasas/variación, es clase B
    if any(k in nombre_lower for k in tasa_keywords):
        return 'B'
    
    # Regla 2: Si el texto indica que puede ser negativo, o de hecho contiene valores negativos empíricos, va a la clase C
    if any(k in nombre_lower for k in negativa_keywords) or tiene_negativos == 1:
        return 'C'
        
    # Regla 3: Por defecto, si no tiene negativos y no es tasa, es un nivel positivo (Clase A)
    return 'A'

      
  def transform(self, df):
        df = df.copy()
        
        def es_constante(a, rtol=1e-10):
            a = np.asarray(a, dtype=float)
            return np.ptp(a) <= rtol * max(1.0, np.abs(a).mean())
        mask_constante = df["serie"].apply(es_constante)
        # Limpiar series constantes
        mask_constante = df["serie"].apply(lambda a: np.all(a == a[0]))
        df_limpio = df[~mask_constante].reset_index(drop=True)
        print(f"Eliminadas: {mask_constante.sum()} de {len(df)}")
        #end Limpiar series constantes
        def comprobar_negativos_fila(fila):
            # Convertir el array de la columna "serie" a numérico (los no convertibles pasan a NaN)
            valores = pd.to_numeric(pd.Series(fila["serie"]), errors="coerce")
            # Si hay algún valor negativo devuelve 1, de lo contrario 0
            return int((valores < 0).any())

        # Aplicar la función fila por fila en el DataFrame
        df_limpio['validacion_signo'] = df_limpio.apply(comprobar_negativos_fila, axis=1)
        df_limpio['Clasificacion_Mejorada'] = df_limpio.apply(self.clasificar_indicador_mejorado, axis=1)
        return df_limpio


#END FACTORY

FACTORY = {
    "adf_kpss" : ADF_KPSS,
    "diff_classification": DIFF_CLASSIFICATION,
}

#function
def make_stationary(kind: str, **params) -> StationaryStep:
    try:
        return FACTORY[kind](**params)
    except KeyError:
        raise ValueError(f"metodo desconocido: {kind!r}. Opciones: {list(FACTORY)}")
#END function
