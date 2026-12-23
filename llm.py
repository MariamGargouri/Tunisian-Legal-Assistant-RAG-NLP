# llm.py — version GEMINI (gratuit avec une clé Google AI Studio)
# La clé est lue dans le fichier .env (à côté de ce fichier) :
#   GEMINI_API_KEY=ta_cle
#   GEMINI_MODEL=gemini-3.5-flash      (optionnel)
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

_PRINCIPAL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# modèles de secours, essayés dans l'ordre si le principal est surchargé (liste vue avec test_gemini.py)
_SECOURS = ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")
MODELES = [_PRINCIPAL] + [m for m in _SECOURS if m != _PRINCIPAL]

KEY = os.getenv("GEMINI_API_KEY")
if not KEY:
    raise SystemExit("Clé introuvable : crée un fichier .env (dans le dossier du projet) contenant la ligne  GEMINI_API_KEY=ta_cle")

try:
    client = genai.Client(api_key=KEY, http_options=types.HttpOptions(timeout=60000))   # 60 s max par appel
except Exception:                                                                        # noqa: BLE001
    client = genai.Client(api_key=KEY)


_epuises = {}      # modèle -> heure où son quota (429) a été épuisé ; on l'évite pendant 10 minutes
PAUSE_QUOTA = 600


def _temporaire(msg: str) -> bool:
    """Erreur passagère : surcharge (503), délai dépassé (504), connexion coupée, ou trop de requêtes à la minute (429 sans 'limit: 0')."""
    surcharge = any(m in msg for m in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "disconnected", "timed out", "Timeout"))
    quota_minute = ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and "limit: 0" not in msg
    return surcharge or quota_minute


def llm(system: str, user: str, max_tokens: int = 1000, modele: str = None) -> str:
    """modele (optionnel) : un modèle à essayer en premier pour cet appel ; les autres restent en secours."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max(max_tokens, 2048),   # marge : les modèles Gemini "réfléchissent" avant de répondre
    )
    derniere_erreur = None
    liste = ([modele] + [m for m in MODELES if m != modele]) if modele else list(MODELES)
    dispo = [m for m in liste if time.time() - _epuises.get(m, 0) > PAUSE_QUOTA]
    liste = dispo or liste                        # si tous sont épuisés, on essaie quand même
    for modele in liste:
        for essai in range(3):
            try:
                r = client.models.generate_content(model=modele, contents=user, config=config)
                try:
                    fin = str(r.candidates[0].finish_reason)
                    if "MAX_TOKENS" in fin:
                        print(f"[llm] {modele} : réponse coupée (MAX_TOKENS), augmente max_tokens", flush=True)
                except Exception:                   # noqa: BLE001
                    pass
                return (r.text or "").strip()
            except Exception as e:                  # noqa: BLE001
                derniere_erreur = e
                msg = str(e)
                print(f"[llm] {modele} (essai {essai + 1}/3) : {type(e).__name__} : {msg[:150]}", flush=True)
                if _temporaire(msg) and essai < 2:
                    attente = 5 * (2 ** essai)          # 5 s, puis 10 s
                    print(f"[llm] erreur passagère, nouvel essai dans {attente} s...", flush=True)
                    time.sleep(attente)
                    continue
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and essai == 2:
                    _epuises[modele] = time.time()   # quota épuisé : on saute ce modèle pour les prochains appels
                    print(f"[llm] {modele} : quota épuisé, ignoré pendant 10 minutes", flush=True)
                break                               # erreur définitive ou 3 essais ratés : modèle suivant
    raise RuntimeError(f"Gemini n'a pas répondu : {derniere_erreur}")