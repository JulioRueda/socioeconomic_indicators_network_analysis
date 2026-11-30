import hydra 
import omegaconf 
from omegaconf import DictConfig
import pandas as pd
from pathlib import Path
DATA_PATH = Path.cwd().parents[0] / "data"
import sys
from preprocessing.mod_data_cleaning import make_cleaner
from preprocessing.mod_embedding_creation import make_embedding
#SEGUIMIENTO DE LOGS

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

#END SEGUIMIENTO DE LOGS

#GENERAL TEMPLATE FOR PREPROCESSING
@hydra.main(config_path="../conf", config_name='config', version_base=None)
def run(cfg:DictConfig):
    
    #I/O operation 
    df = pd.read_csv(cfg.raw_data_path)
    #END I/O operation
    
    cleaner = make_cleaner(**cfg.cleaner)
    cleaned_df = cleaner(df)
    embedding_maker = make_embedding(**cfg.embedding) 
    df_emb     = embedding_maker(cleaned_df)
    

    #I/O operations
    df_emb.to_parquet(DATA_PATH / "processed" / "test_of_integration.parquet")
    #END I/O operation

#END GENERAL TEMPLATE FOR PREPROCESSING

#CALLING AS FILE
if __name__ == "__main__":
  run()