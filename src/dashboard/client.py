import requests

from src.config import API_URL


def query(q: str) -> dict:
    resp = requests.post(f"{API_URL}/query", json={"query": q}, timeout=120)
    resp.raise_for_status()
    return resp.json()
