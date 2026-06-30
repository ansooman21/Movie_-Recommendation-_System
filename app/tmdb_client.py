
import requests
from app.config import TMDB_API_KEY, TMDB_BASE_URL, TMDB_IMAGE_BASE_URL
from app.db import get_cached_movies, set_cached_movies


class TMDbError(Exception):
    pass


_genre_map = None  


def _get_genre_map():
    global _genre_map
    if _genre_map is None:
        resp = requests.get(
            f"{TMDB_BASE_URL}/genre/movie/list",
            params={"api_key": TMDB_API_KEY},
            timeout=5,
        )
        resp.raise_for_status()
        _genre_map = {g["id"]: g["name"] for g in resp.json().get("genres", [])}
    return _genre_map


def search_person(actor_name: str):
    """Find the TMDb person id for an actor name. Returns None if no match."""
    query = actor_name.replace("_", " ")
    resp = requests.get(
        f"{TMDB_BASE_URL}/search/person",
        params={"api_key": TMDB_API_KEY, "query": query},
        timeout=5,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        return None
    return results[0]["id"]  


def get_top_movies(actor_name: str, top_n: int = 10):
    """Top N movies for an actor, sorted by rating then popularity."""
    cached = get_cached_movies(actor_name)
    if cached is not None:
        return cached[:top_n]

    person_id = search_person(actor_name)
    if person_id is None:
        raise TMDbError(f"No TMDb match for actor '{actor_name}'")

    resp = requests.get(
        f"{TMDB_BASE_URL}/person/{person_id}/movie_credits",
        params={"api_key": TMDB_API_KEY},
        timeout=5,
    )
    resp.raise_for_status()
    cast = resp.json().get("cast", [])

    movies = [m for m in cast if m.get("vote_average") and m.get("release_date")]
    movies.sort(key=lambda m: (m["vote_average"], m.get("popularity", 0)), reverse=True)

    genre_map = _get_genre_map()
    enriched = []
    for m in movies[:top_n]:
        enriched.append({
            "title": m.get("title"),
            "poster_url": f"{TMDB_IMAGE_BASE_URL}{m['poster_path']}" if m.get("poster_path") else None,
            "genres": [genre_map.get(gid, "Unknown") for gid in m.get("genre_ids", [])],
            "rating": m.get("vote_average"),
            "release_year": int(m["release_date"][:4]) if m.get("release_date") else None,
            "overview": m.get("overview", ""),

            "runtime_minutes": None,
        })

    set_cached_movies(actor_name, enriched)
    return enriched
