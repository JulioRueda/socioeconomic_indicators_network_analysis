import pandas as pd 
import numpy as np
import logging
from abc import ABC, abstractmethod
from pathlib import Path
import sys
SRC_PATH  = Path.cwd().parents[0]
sys.path.append(str(SRC_PATH))
from data_utils import SeriesIndicadores
# FACTORY FOR DATA CLEANING PROCESS 


# complemento de loggings en el main_preprocessing.py
logger = logging.getLogger(__name__)


#GENERAL CLASS
class DataCleaningStep(ABC):
    """ General class for data preprocessing: 
    It recieves a dataframe and returns a dataframe
    """
    @abstractmethod
    def transform(self,df: pd.DataFrame) -> pd.DataFrame:
        pass
    
    #con esta función solo invocas a la clase en el main y te da la info de la transformacion
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        before = df.shape
        logger.info("%s: inicio %s", type(self).__name__, before)
        result = self.transform(df)
        logger.info("%s: fin %s -> %s", type(self).__name__, before, result.shape)
        return result
    
    
#END GENERAL CLASS 
#---------------------------------------------------------
#FACTORY OPTIONS
class CleaningV1(DataCleaningStep):
    
    #Inicializador
    def __init__(self, MIN_ROW, MIN_COL):
        #aquí van solo los parámetros especificos de esta clase
      self.MIN_ROW = MIN_ROW
      self.MIN_COL = MIN_COL
      
    def transform(self, df):
        df = df.copy()
        df.reset_index()
        ANHOS = [str(y) for y in range(1960, 2029)]
        for col in ANHOS:
            if col != 'Embedding':
                try:
                        df[col] = df[col].str.replace(",", "", regex=False)
                        df[col] = df[col].str.replace(" ", "", regex=False)
                except:
                        pass
            
            df[col] = df[col].replace({'n.d.':np.nan})
        dz = pd.DataFrame()
        dz['indicador'] = df['Indicador']
        dz['serie'] = list(df[ANHOS].values)
        
        si = SeriesIndicadores(dz)
        si_limpio = si.limpiar_valores_nulos(min_fila=self.MIN_ROW, min_columna=self.MIN_COL)
        df_limpio = si_limpio.to_frame()   # columnas: indicador, serie (+ embedding si existía)
        
        return df_limpio
class CleaningV2(DataCleaningStep):
    
    #Inicializador
    def __init__(self, MIN_ROW, MIN_COL):
        #aquí van solo los parámetros especificos de esta clase
      self.MIN_ROW = MIN_ROW
      self.MIN_COL = MIN_COL
      
    def transform(self, df):
        df = df.copy()
        df.reset_index()
        ANHOS = [str(y) for y in range(1960, 2029)]
        for col in ANHOS:
            if col != 'Embedding':
                try:
                        df[col] = df[col].str.replace(",", "", regex=False)
                        df[col] = df[col].str.replace(" ", "", regex=False)
                except:
                        pass
            
            df[col] = df[col].replace({'n.d.':np.nan})
        dz = pd.DataFrame()
        dz['indicador'] = df['Indicador']
        dz['serie'] = list(df[ANHOS].values)
        
        si = SeriesIndicadores(dz)
        si_limpio = si.limpiar_valores_nulos(min_fila=self.MIN_ROW, min_columna=self.MIN_COL)
        df_limpio = si_limpio.to_frame()   # columnas: indicador, serie (+ embedding si existía)
        
        def sin_2021(row):
          serie = np.array(row['serie'], dtype=float)
          serie = np.delete(serie, [20, 21])
          return serie
        df_limpio['serie'] = df_limpio.apply(sin_2021, axis=1)
        return df_limpio
#END FACTORY OPTIONS
#---------------------------------------------------------
FACTORY = {
    "cleaningv1": CleaningV1,
    "cleaningV2": CleaningV2,
}

#function
def make_cleaner(kind: str, **params) -> DataCleaningStep:
    try:
        return FACTORY[kind](**params)
    except KeyError:
        raise ValueError(f"Cleaner desconocido: {kind!r}. Opciones: {list(FACTORY)}")
#END function


