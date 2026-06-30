"""
Central config. Reads from a .env file (see .env.example) so secrets never
get hardcoded or committed to GitHub.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

load_dotenv()

# --- TMDb ---
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

# --- Face engine ---
DETECTOR_BACKEND = "retinaface"   
RECOGNITION_MODEL = "ArcFace"     

RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.40"))

# --- Storage paths ---
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "data/faiss_index/actors.index")
LABELS_PATH = os.getenv("LABELS_PATH", "data/faiss_index/labels.pkl")
DB_PATH = os.getenv("DB_PATH", "data/cache.db")
