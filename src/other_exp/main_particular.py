import pandas as pd 
import numpy as np 
import networkx as nx

#paths requeridos
from pathlib import Path
import sys
cwd = Path.cwd()
SRC_PATH  = Path.cwd() / "src"
DATA_PATH = Path.cwd()/ "data"
#print(SRC_PATH)
#print(DATA_PATH)

from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt 
import seaborn as sns
import mlflow
import hydra
import os 
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import warnings
#warnings.filterwarnings('ignore')
import omegaconf
from omegaconf import OmegaConf, DictConfig
from build_net import get_components_matrix, divide_net, get_comunnities, consensus_communities

@hydra.main(config_path='configs', config_name='config', version_base=None)
def run(cfg:DictConfig):
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg.experiment_name)
    with mlflow.start_run(run_name= f"{cfg.experiment_name}_{cfg.DB}_beta{cfg.BETA}_tol{cfg.ABS_TOL}"):
        
        
        # Get data
        df = pd.read_parquet(DATA_PATH / "processed" / f"{cfg.DB}_SERIES_EMB.parquet") 
        
        #Calculate matrices 
        series_matrix = np.vstack(df.serie)
        M_tau = np.corrcoef(series_matrix)
        emb_matrix = np.vstack(df.embedding)
        M_sigma = cosine_similarity(emb_matrix)
        
        M = (1-cfg.BETA)*M_sigma + cfg.BETA*M_tau
        G, metricas, componentes, tamanhos = get_components_matrix(matriz_adyacencia=M, threshold=cfg.ABS_TOL)
        Gc = G.subgraph(componentes[0]).copy()
        G_pos, G_neg = divide_net(Gc)
        
        
        
        print('Componentes:')
        def tamanos_ordenados(componentes, descendente=True):
            """Devuelve la lista ordenada con el tamaño de cada conjunto."""
            return sorted((len(c) for c in componentes), reverse=descendente)
        print(tamanos_ordenados(componentes))
        
        
        
        #Communities
        # communities = get_comunnities(G_pos)
        def resumen_diccionario(d: dict[str, list]) -> tuple[int, float]:
            """Devuelve la cantidad de keys y el tamaño promedio de las listas."""
            n_keys = len(d)
            if n_keys == 0:
                return 0, 0.0
            promedio = sum(len(lista) for lista in d.values()) / n_keys
            return n_keys, promedio
        
        def solo_tamanos(communities, descendente=True):
            """Lista ordenada solo con los tamaños."""
            return sorted((len(n) for n in communities.values()), reverse=descendente)
        
        try:
            pos_communities, pos_report = consensus_communities(G_pos)
            pos_n_keys, pos_promedio = resumen_diccionario(pos_communities)
            print('tamaños de comunidades positivas')
            print(solo_tamanos(pos_communities))
            
        except Exception as e:
            print('error en detectar comunidades positivas')
            print(e)
        
        try: 
            neg_communities, neg_report = consensus_communities(G_neg)
            neg_n_keys, neg_promedio = resumen_diccionario(neg_communities)
        except Exception as e:
            print('error en detectar comunidades negativas')
            print(e)
            
        #################        LOGS
        #mlflow.log_figure(g.figure, "myfigure/.png")
        
        
        #logs of config
        mlflow.log_param('dataset',cfg.DB)
        mlflow.log_param('beta', cfg.BETA) 
        mlflow.log_param('abs_tol', cfg.ABS_TOL)
        # logs of main network
        for key,value in metricas.items():
            mlflow.log_metric(f'general_{key}', value)
        # Log of giant component
        metricas_gc = {
            "nodos": Gc.number_of_nodes(),
            "aristas": Gc.number_of_edges(),
            "densidad": nx.density(Gc)
        }
        for key,value in metricas_gc.items():
            mlflow.log_metric(f'giantComponent_{key}', value)
                  
        # Logs positive network
        metricas_gpos = {
                    "nodos": G_pos.number_of_nodes(),
                    "aristas": G_pos.number_of_edges(),
                    "densidad": nx.density(G_pos)
                }
        for key,value in metricas_gpos.items():
            mlflow.log_metric(f'Positive_{key}', value)
            
        # Logs negative network
        metricas_gneg = {
                            "nodos": G_neg.number_of_nodes(),
                            "aristas": G_neg.number_of_edges(),
                            "densidad": nx.density(G_neg)
                        }
        for key,value in metricas_gneg.items():
            mlflow.log_metric(f'Negative_{key}', value)
            
        # Log positive network Leiden 
        try:
            mlflow.log_metric('positive_n_communities', pos_n_keys)
            mlflow.log_metric('positive_average_com_size', pos_promedio)
            for key,value in pos_report.items():
                mlflow.log_metric(f'pos_{key}',value)
            
        except Exception as e:
            print('error en metricas de comunidades positivas')
            print(e)
            
        try:
            mlflow.log_metric('negative_n_communities', neg_n_keys)
            mlflow.log_metric('negative_average_com_size', neg_promedio)
            for key,value in neg_report.items():
                mlflow.log_metric(f'neg_{key}',value)
        except:
            print('error en metricas de comunidades negativas')


if __name__ == "__main__":
  run()