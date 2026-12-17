import hydra 
import omegaconf 
from omegaconf import DictConfig
import pandas as pd
from pathlib import Path
DATA_PATH = Path.cwd() / "data"
import sys
from preprocessing.mod_data_cleaning import make_cleaner
from preprocessing.mod_embedding_creation import make_embedding
from preprocessing.mod_stationary import make_stationary
from preprocessing.mod_differences import make_differences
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
    
    #Clean step
    cleaner = make_cleaner(**cfg.cleaner)
    cleaned_df = cleaner(df)
    #Embedding step
    embedding_maker = make_embedding(**cfg.embedding) 
    df_emb     = embedding_maker(cleaned_df)
    # Classify step
    stationary_maker = make_stationary(kind=cfg.stationary.kind)
    df_est = stationary_maker(df_emb)
    # Differences step
    diff_maker = make_differences(kind=cfg.difference.kind)
    final_df = diff_maker(df_est)

       #I/O operations
    final_df.to_parquet( rf"/content/drive/MyDrive/{cfg.cleaner.kind}_{cfg.embedding.selected_model[:3]}_{cfg.stationary.kind}_test_of_integration.parquet")
    #END I/O operation

#END GENERAL TEMPLATE FOR PREPROCESSING

#CALLING AS FILE
if __name__ == "__main__":
  run()
