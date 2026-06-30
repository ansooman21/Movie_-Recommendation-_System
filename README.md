# Actor Face Recognition & Movie Recommendation System

An AI-powered Movie Recommendation API built using **FastAPI**, **DeepFace**, **FAISS**, **SQLite**, and **The Movie Database (TMDb) API**.

The application recognizes an actor from an uploaded image using face recognition and recommends the actor's top-rated movies fetched from TMDb.

---
# Features

- Actor Face Recognition using DeepFace (ArcFace)
- Face Detection using RetinaFace
- Fast similarity search using FAISS
- Movie recommendations from TMDb API
- SQLite caching to reduce repeated API calls
- REST API built with FastAPI

---

# System Architecture

```
                User Uploads Image
                        │
                FastAPI API Server
                   (main.py)
                        │
                Face Detection
                (RetinaFace)
                        │
                Face Embedding
                  (ArcFace)
                        │
             FAISS Similarity Search
                        │
             Recognized Actor Name
                        │
              SQLite Cache Check
                 │            │
            Cached        Not Cached
                 │            │
            Return Data    TMDb API
                                │
                     Top Rated Movies
                                │
                       JSON Response
```




# Running the Project


python -m venv .venv
.venv\Scripts\activate


pip install -r requirements.txt

then put you TMDB Api key


python -m scripts.build_index


uvicorn app.main:app --reload

