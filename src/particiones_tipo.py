"""
El mismo análisis de particiones_v5_f3.py usando TIPO como etiqueta externa.
Requiere particiones_v5_f3.py en la misma carpeta y data/tipo_v5.csv
(lo genera recuperar_tipo.py). Parámetros en configs/config_tipo.yaml.

    python particiones_tipo.py
"""
import hydra
from omegaconf import DictConfig

from particiones_v5_f3 import correr


@hydra.main(config_path="configs", config_name="config_tipo", version_base=None)
def main(cfg: DictConfig):
    correr(cfg)


if __name__ == "__main__":
    main()
