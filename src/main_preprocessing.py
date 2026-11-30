import hydra 
import omegaconf 
from omegaconf import DictConfig
import pandas as pd
from pathlib import Path
import sys
from preprocessing.mod_data_cleaning import make_cleaner

#SEGUIMIENTO DE LOGS

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

#END SEGUIMIENTO DE LOGS

#GENERAL TEMPLATE FOR PREPROCESSING
@hydra()
def run(cfg:DictConfig):
    
    #I/O operation 
    df = pd.read_csv(cfg.raw_data_path)
    #END I/O operation
    
    cleaner = make_cleaner(**cfg.cleaner)
    cleaned_df = cleaner(df)
    

    #I/O operations
    
    #END I/O operation

#END GENERAL TEMPLATE FOR PREPROCESSING

#CALLING AS FILE
if __name__ == "__main__":
  run()