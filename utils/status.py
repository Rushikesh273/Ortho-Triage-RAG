"""Health checks for the local model server (Ollama)."""

from utils.slm_rag import SLM, ollama


def model_status():
    """Return (ok, message). Checks that Ollama runs and the model is pulled. Never raises."""
    if ollama is None:
        return False, "The ollama Python package is missing. Run: pip install -r requirements.txt"
    try:
        listing = ollama.Client(timeout=5).list()
        models = getattr(listing, "models", None)
        if models is None and isinstance(listing, dict):
            models = listing.get("models", [])
        names = []
        for m in models or []:
            name = getattr(m, "model", None) or (m.get("model") or m.get("name") if isinstance(m, dict) else "")
            names.append(name or "")
        if any(n == SLM or n.startswith(SLM + ":") or n.startswith(SLM) for n in names):
            return True, f"Model ready: {SLM}"
        hint = f" Installed: {', '.join(n for n in names if n)[:80]}." if any(names) else ""
        return False, f"Ollama is running but {SLM} is missing. Run: ollama pull {SLM}.{hint}"
    except Exception as e:
        return False, f"Ollama is not reachable ({type(e).__name__}). Start the Ollama app or run: ollama serve"
