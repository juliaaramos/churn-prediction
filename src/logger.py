import logging
from datetime import datetime
import os

# Nome do arquivo (melhor usar ano-mês-dia para ordenação lexicográfica)
LOG_FILE = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"

# Define o diretório raiz do projeto subindo dois níveis a partir do local deste arquivo
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Diretório de logs
logs_dir = os.path.join(PROJECT_ROOT, "logs")

# Garante que a pasta exista
os.makedirs(logs_dir, exist_ok=True)

# Caminho final do arquivo
LOG_FILE_PATH = os.path.join(logs_dir, LOG_FILE)

# Configura logging
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

# Exemplo de uso
logging.info("Logger configurado. Arquivo: %s", LOG_FILE_PATH)
