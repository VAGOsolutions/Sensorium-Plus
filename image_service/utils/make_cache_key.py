import hashlib

def make_cache_key(session_id: str, query: str, top_k: int) -> str:
    """
    Generates a normalized cache key from a search query and result count.

    The query is stripped of leading/trailing whitespace and lowercased
    before hashing to ensure case-insensitive cache hits
    (e.g. "Roter Apfel" and "roter apfel" resolve to the same key).

    Args:
        session_id: session_id string
        query: The search query string.
        top_k: The number of results requested.

    Returns:
        A 32-character MD5 hex digest uniquely identifying the query/top_k combination.
    """
    raw = f"{session_id}:{query.strip().lower()}:{top_k}"
    return hashlib.md5(raw.encode()).hexdigest()