import pandas as pd 
import numpy as np 
import networkx as nx
#paths requeridos
from pathlib import Path
import sys
cwd = Path.cwd()
SRC_PATH  = Path.cwd() / "src"
DATA_PATH = Path.cwd()/ "data"
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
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
        
        
        #I/O operation
        df = pd.read_parquet(DATA_PATH / "processed" / f"{cfg.DB}_SERIES_EMB.parquet") 
        #END I/O operation
        
        

        #Calculate matrices 
        series_matrix = np.vstack(df.serie)
        M_tau = np.corrcoef(series_matrix)
        emb_matrix = np.vstack(df.embedding)
        M_sigma = cosine_similarity(emb_matrix)
        
        def asociacion_sigma_rho(M_sigma, M_tau, umbrales=(0.5, 0.7, 0.8, 0.9, 0.95), top=0.01):
            iu = np.triu_indices_from(M_sigma, k=1)          # solo pares i<j
            s, r = M_sigma[iu], M_tau[iu]
            ok = np.isfinite(s) & np.isfinite(r)             # por si quedó una serie constante
            s, r = s[ok], r[ok]
            a = np.abs(r)
            out = {"assoc_n_pairs": s.size,
                "assoc_spearman_rho": spearmanr(s, r)[0],
                "assoc_spearman_absrho": spearmanr(s, a)[0]}
            sel = s >= np.quantile(s, 1 - top)               # top 1% de similitud semántica
            for t in umbrales:
                y = a >= t
                if y.sum() < 50:
                    continue
                out[f"assoc_auc_t{t}"] = roc_auc_score(y, s)
                out[f"assoc_lift_t{t}"] = y[sel].mean() / y.mean()
            return out
        
        mlflow.log_metrics(asociacion_sigma_rho(M_sigma, M_tau))
        
        
        if cfg.normalization == "estandarizar":
            M_tau   = (M_tau - M_tau.mean()) / M_tau.std()    
            M_sigma = (M_sigma - M_sigma.mean()) / M_sigma.std()
        mlflow.log_param("normalization", cfg.normalization)
        M = (1-cfg.BETA)*M_sigma + cfg.BETA*M_tau
        G, metricas, componentes, tamanhos = get_components_matrix(matriz_adyacencia=M, threshold=cfg.ABS_TOL)
        Gc = G.subgraph(componentes[0]).copy()
        G_pos, G_neg = divide_net(Gc)
        
        
        
        #Communities
        # communities = get_comunnities(G_pos)
        def resumen_diccionario(d: dict[str, list]) -> tuple[int, float]:
            """Devuelve la cantidad de keys y el tamaño promedio de las listas."""
            n_keys = len(d)
            if n_keys == 0:
                return 0, 0.0
            promedio = sum(len(lista) for lista in d.values()) / n_keys
            return n_keys, promedio
        try:
            pos_communities, pos_report = consensus_communities(G_pos)
            pos_n_keys, pos_promedio = resumen_diccionario(pos_communities)
            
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