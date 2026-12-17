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

from hydra.utils import to_absolute_path
from preprocessing.mod_cache import cached_embedding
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
    cleaner = make_cleaner(**cfg.cleaner1)
    cleaned_df = cleaner(df)
    #Embedding step
    df_emb = cached_embedding(
        cleaned_df,
        cfg.embedding,
        make_embedding,
        cache_dir=Path(to_absolute_path("data/cache/embeddings")),
    )
    #Clean step
    cleaner = make_cleaner(**cfg.cleaner2)
    df_emb = cleaner(df_emb)
    # Classify step
    stationary_maker = make_stationary(kind=cfg.stationary.kind)
    df_est = stationary_maker(df_emb)
    # Differences step
    diff_maker = make_differences(kind=cfg.difference.kind)
    final_df = diff_maker(df_est)

       #I/O operations
    final_df.to_parquet( rf"/content/drive/MyDrive/{cfg.raw_data_path[-16:-4]}_{cfg.cleaner1.kind}_{cfg.embedding.selected_model[:3]}_{cfg.cleaner2.opcion_cleaning}_{cfg.stationary.kind}_test_of_integration.parquet")
    #END I/O operation

#END GENERAL TEMPLATE FOR PREPROCESSING

#CALLING AS FILE
if __name__ == "__main__":
  run()
