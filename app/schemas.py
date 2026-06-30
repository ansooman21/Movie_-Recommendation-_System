
from pydantic import BaseModel
from typing import List, Optional


class MovieResult(BaseModel):
    title: str
    poster_url: Optional[str] = None
    genres: List[str] = []
    rating: float
    release_year: Optional[int] = None
    overview: str = ""
    runtime_minutes: Optional[int] = None
    trailer_url: Optional[str] = None


class FaceMatch(BaseModel):
    actor_name: str               
    confidence: float            
    movies: List[MovieResult] = []


class PredictResponse(BaseModel):
    faces_detected: int
    results: List[FaceMatch]


class HealthResponse(BaseModel):
    status: str          
    model_loaded: bool
