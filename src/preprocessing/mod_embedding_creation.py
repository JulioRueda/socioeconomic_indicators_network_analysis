import transformers
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import logging
from abc import abstractmethod, ABC 

# complemento de loggings en el main_preprocessing.py
logger = logging.getLogger(__name__)


#GENERAL
class EmbeddingStep(ABC):
    @abstractmethod
    def run(self, df:pd.DataFrame) -> pd.DataFrame:
        ... 
        
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
            before = df.shape
            logger.info("%s: inicio %s", type(self).__name__, before)
            result = self.run(df)
            logger.info("%s: fin %s -> %s", type(self).__name__, before, result.shape)
            return result
#END GENERAL 
#---------------------------------------------------------
#FACTORY OPTIONS

class TF_IDF(EmbeddingStep):
    ... 
    
class LanguageModel(EmbeddingStep):
    def __init__(self, selected_model, length_input):
         self.downloaded_model = selected_model
         self.max_seq_length = length_input 
    def run(self, df):
        df = df.copy()
        model = SentenceTransformer(self.downloaded_model, trust_remote_code=True)
        def get_embeddings(text_series):
            return text_series.apply(lambda x: model.encode(x, task = "text-matching",convert_to_tensor=False))
        df['embedding'] = get_embeddings(df['indicador'])
        
        return df
    

FACTORY = {
    "tf_idf": TF_IDF, 
    "language_model": LanguageModel,
}

#function
def make_embedding(kind: str, **params) -> EmbeddingStep:
    try:
        return FACTORY[kind](**params)
    except KeyError:
        raise ValueError(f"embedding desconocido: {kind!r}. Opciones: {list(FACTORY)}")
#END function
