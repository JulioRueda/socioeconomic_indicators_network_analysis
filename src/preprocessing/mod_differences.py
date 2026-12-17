from abc import ABC, abstractmethod
import logging
import pandas as pd
import numpy as np
# complemento de loggings en el main_preprocessing.py
logger = logging.getLogger(__name__)


#GENERAL CLASS
class DifferenceStep(ABC):
    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        ... 
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
            before = df.shape
            logger.info("%s: inicio %s", type(self).__name__, before)
            result = self.transform(df)
            logger.info("%s: fin %s -> %s", type(self).__name__, before, result.shape)
            return result

#END GENERAL CLASS

#FACTORY

class FirstDifferences(DifferenceStep):
    def diferenciar_no_estacionarias(self, df: pd.DataFrame,
                                 col_serie: str = "serie",
                                 col_estado: str = "clasificacion",
                                 etiqueta_no_estacionaria: str = "no estacionaria"
                                 ) -> pd.DataFrame:
        """
        Aplica primeras diferencias a las series no estacionarias y deja
        intactas (en valores) las estacionarias, de modo que todas las series
        resultantes tengan la misma longitud.
    
        La primera diferencia de una serie de n observaciones tiene n-1
        valores. Para igualar longitudes, a las series estacionarias se les
        descarta la primera observación. Así todas quedan con n-1 registros y
        la posición k de cada serie corresponde al mismo instante de tiempo.
    
        Parámetros
        ----------
        df : pd.DataFrame
            DataFrame con una columna de series (np.ndarray) y otra con su
            clasificación.
        col_serie : str
            Nombre de la columna con las series.
        col_estado : str
            Nombre de la columna con la clasificación.
        etiqueta_no_estacionaria : str
            Valor de `col_estado` que identifica a las series que deben
            diferenciarse. Cualquier otro valor (incluido NaN) se trata como
            "no diferenciar".
    
        Retorna
        -------
        pd.DataFrame
            Copia del DataFrame con la columna de series transformada y una
            columna booleana adicional 'diferenciada'.
        """
        out = df.copy()
        series = [np.asarray(s, dtype=float).ravel() for s in out[col_serie]]
    
        longitudes = {s.size for s in series}
        if len(longitudes) != 1:
            raise ValueError(
                f"Las series originales deben tener la misma longitud; "
                f"se encontraron longitudes distintas: {sorted(longitudes)}."
            )
        if longitudes.pop() < 2:
            raise ValueError("Las series deben tener al menos 2 observaciones.")
    
        a_diferenciar = (out[col_estado] == etiqueta_no_estacionaria).to_numpy()
    
        nuevas = np.empty(len(series), dtype=object)
        for i, (s, flag) in enumerate(zip(series, a_diferenciar)):
            nuevas[i] = np.diff(s) if flag else s[1:]
    
        out[col_serie] = pd.Series(nuevas, index=out.index)
        out["diferenciada"] = a_diferenciar
        return out
    def transform(self, df):
        df = df.copy() 
        df_diff = self.diferenciar_no_estacionarias(df,
                                 col_serie = "serie",
                                 col_estado = "estacionariedad",
                                 etiqueta_no_estacionaria = "no estacionaria"
                                 )
        
        def es_constante(a, rtol=1e-10):
            a = np.asarray(a, dtype=float)
            return np.ptp(a) <= rtol * max(1.0, np.abs(a).mean())
        # Limpiar series constantes
        mask_constante = df_diff["serie"].apply(es_constante)
        df_limpio = df_diff[~mask_constante].reset_index(drop=True)
        print(f"Eliminadas: {mask_constante.sum()} de {len(df_diff)}")
        #end Limpiar series constantes
        
        return df_limpio
         
class SelecDiff(DifferenceStep):

    def diferenciacion_selectiva(self, row):
      serie = np.array(row['serie'], dtype=float)
      clase = row['Clasificacion_Mejorada']
      if clase == 'A':
        # Para evitar valores <= 0 en el logaritmo natural, reemplazamos por un valor mínimo positivo
        serie_segura = np.where(serie <= 0, 1e-9, serie)
        log_serie = np.log(serie_segura)
        return np.diff(log_serie)
      else: 
          # Para clases B y C, aplicamos primeras diferencias
          return np.diff(serie)

    def transform(self, df):
        df = df.copy() 
        df_diff = df.apply(self.diferenciacion_selectiva, axis=1)
        
        def es_constante(a, rtol=1e-10):
            a = np.asarray(a, dtype=float)
            return np.ptp(a) <= rtol * max(1.0, np.abs(a).mean())
        # Limpiar series constantes
        mask_constante = df_diff["serie"].apply(es_constante)
        df_limpio = df_diff[~mask_constante].reset_index(drop=True)
        print(f"Eliminadas: {mask_constante.sum()} de {len(df_diff)}")
        #end Limpiar series constantes
        
        return df_limpio
         
#END FACTORY

FACTORY = {
    "first_diff": FirstDifferences,
    "selec_diff": SelecDiff,
}

# function 
def make_differences(kind: str, **params) -> DifferenceStep:
    try:
        return FACTORY[kind](**params)
    except KeyError:
        raise ValueError(f"diferencias desconocido: {kind!r}. Opciones: {list(FACTORY)}")
#END function
