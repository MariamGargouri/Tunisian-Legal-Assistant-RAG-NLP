# stt.py — voix -> texte pour le chatbot Majalla (tounsi).
# Compatible avec app.py : etat(), precharger(), transcrire(), transcrire_detail().
#
# Ce qui change par rapport à l'ancienne version :
#   1. l'audio est nettoyé avant Whisper (mono 16 kHz, volume normalisé, silence/bruit écartés)
#   2. Whisper reçoit un "initial_prompt" avec le vocabulaire de la Majalla -> il hésite moins sur النفقة، الحضانة، الهبة...
#   3. réglages anti-hallucination (condition_on_previous_text=False, VAD moins agressif, températures de secours)
#   4. option STT_MOTEUR=gemini : l'audio est envoyé à Gemini (déjà utilisé dans llm.py), qui comprend mieux le tounsi que Whisper small
#   5. dictionnaire CORRECTIONS : tu y ajoutes les erreurs répétées que tu vois dans les CSV
#
# Variables d'environnement (fichier .env ou terminal) :
#   STT_MOTEUR   = whisper (défaut) | gemini | gemini_puis_whisper
#   WHISPER_SIZE = small (défaut) | medium | large-v3 | large-v3-turbo | chemin d'un modèle fine-tuné (ex : models/whisper-tounsi-ct2)
#   STT_PROMPT   = 1 (défaut : vocabulaire donné à Whisper) | 0 (à tester avec un modèle fine-tuné)
import io
import os
import re
import threading
import time
import wave

import numpy as np
from dotenv import load_dotenv

load_dotenv()  # lit le .env AVANT les os.getenv ci-dessous

TAILLE = os.getenv("WHISPER_SIZE", "small").strip()
MOTEUR = os.getenv("STT_MOTEUR", "whisper").strip().lower()
AVEC_PROMPT = os.getenv("STT_PROMPT", "1").strip() != "0"

SR = 16000
DUREE_MIN = 0.7      # secondes : en dessous -> "trop_court"
DUREE_MAX = 60.0     # secondes : au-delà on coupe -> "tronque"

# Vocabulaire donné à Whisper comme "début de phrase" : il l'imite (graphie et mots).
# Mets ici les mots que TU dis vraiment, dans ta façon de parler (sfaxien, etc.).
PROMPT_WHISPER = (
    "سؤال بالدارجة التونسية على مجلة الأحوال الشخصية: النفقة، الطلاق، الحضانة، الهبة، "
    "الوصية، الميراث، الزواج، جراية، العدة، الراجل، المرا، الأولاد، المحكمة، عقد، "
    "شنوة الإجراءات، كيفاش، ينجم، لازم."
)
# Mots que Whisper doit privilégier (utilisé seulement si ta version de faster-whisper le permet)
HOTWORDS = "النفقة الطلاق الحضانة الهبة الوصية الميراث الزواج جراية العدة المحكمة"

# Erreurs fréquentes -> forme correcte. À remplir au fur et à mesure avec data/resultats_stt_*.csv.
# Exemple (format) : "لهيب": "الهبة"
CORRECTIONS: dict = {}

PROMPT_GEMINI = (
    "Transcris fidèlement cet enregistrement audio. La personne parle en dialecte tunisien "
    "(parfois avec des mots français) et pose une question sur le droit de la famille tunisien "
    "(مجلة الأحوال الشخصية : mariage, divorce, نفقة, حضانة, هبة, وصية, ميراث).\n"
    "Règles : écris en lettres arabes, mot pour mot comme dit ; ne traduis pas ; ne corrige pas la "
    "grammaire ; ne réponds pas à la question ; garde les mots français en lettres latines. "
    "S'il n'y a aucune parole audible, réponds exactement : [vide]\n"
    "Réponds uniquement avec la transcription."
)


class Resultat:
    """Ce que app.py attend : texte, niveau (haute/moyenne/faible), code, confiance, temps_calcul."""

    def __init__(self, texte="", niveau="moyenne", code="ok", confiance=None, temps_calcul=0.0, moteur=""):
        self.texte, self.niveau, self.code = texte, niveau, code
        self.confiance, self.temps_calcul, self.moteur = confiance, temps_calcul, moteur


# ----------------------------------------------------------------------------------------------
# Chargement du modèle (en arrière-plan pour ne pas bloquer l'ouverture de la page)
# ----------------------------------------------------------------------------------------------
_modeles = {}
_etat = "vide"          # vide | chargement | pret | erreur
_verrou = threading.Lock()


def etat() -> str:
    return "chargement" if _etat == "chargement" else "pret"


def _charger(taille=None):
    global _etat
    taille = taille or TAILLE
    with _verrou:
        if taille not in _modeles:
            _etat = "chargement"
            print(f"[stt] chargement de Whisper '{taille}' (la 1re fois : téléchargement)...", flush=True)
            try:
                from faster_whisper import WhisperModel
                _modeles[taille] = WhisperModel(taille, device="cpu", compute_type="int8")
            except Exception:
                _etat = "erreur"
                raise
            print(f"[stt] Whisper '{taille}' prêt", flush=True)
        _etat = "pret"
    return _modeles[taille]


def precharger():
    """Appelé par app.py au démarrage. Inutile si on n'utilise que Gemini."""
    if MOTEUR == "gemini":
        return
    threading.Thread(target=lambda: _charger(), daemon=True).start()


def liberer():
    """Libère la mémoire (utile pour comparer plusieurs tailles dans bench_stt.py)."""
    import gc
    _modeles.clear()
    gc.collect()


# ----------------------------------------------------------------------------------------------
# Audio : lecture + nettoyage
# ----------------------------------------------------------------------------------------------
def _lire_audio(chemin: str) -> np.ndarray:
    """Tout format (wav, m4a, mp3, ogg, webm...) -> float32 mono 16 kHz. Utilise PyAV déjà installé avec faster-whisper."""
    from faster_whisper.audio import decode_audio
    return decode_audio(chemin, sampling_rate=SR)


def _nettoyer(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    audio = audio - float(np.mean(audio))                    # enlève le décalage continu
    crete = float(np.max(np.abs(audio)))
    if crete > 1e-4:
        audio = audio * (0.95 / crete)                       # volume normalisé : voix faible -> mieux entendue
    return audio.astype(np.float32)


def _wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return tampon.getvalue()


def _corriger(texte: str) -> str:
    for faux, juste in CORRECTIONS.items():
        texte = texte.replace(faux, juste)
    return re.sub(r"\s+", " ", texte).strip()


# ----------------------------------------------------------------------------------------------
# Moteur 1 : Whisper
# ----------------------------------------------------------------------------------------------
def _whisper(audio: np.ndarray, taille=None, avec_prompt=None):
    if avec_prompt is None:
        avec_prompt = AVEC_PROMPT
    modele = _charger(taille)
    options = dict(
        language="ar",                       # on force l'arabe (le prompt contient déjà quelques mots français si besoin)
        beam_size=5,
        best_of=5,
        temperature=[0.0, 0.2, 0.4],         # si le 1er essai est mauvais, Whisper réessaie
        condition_on_previous_text=False,    # évite que Whisper répète/invente à partir de la phrase d'avant
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        vad_filter=True,
        vad_parameters=dict(threshold=0.35, min_silence_duration_ms=600, speech_pad_ms=400),  # ne coupe plus le début des mots
    )
    if avec_prompt:
        options["initial_prompt"] = PROMPT_WHISPER
        options["hotwords"] = HOTWORDS
    try:
        segments, _ = modele.transcribe(audio, **options)
    except TypeError:                        # ancienne version de faster-whisper sans "hotwords"
        options.pop("hotwords", None)
        segments, _ = modele.transcribe(audio, **options)
    segments = list(segments)
    if not segments:
        return "", None
    texte = " ".join(s.text.strip() for s in segments).strip()
    duree = sum(max(s.end - s.start, 0.01) for s in segments)
    # confiance = exp(logprob moyen pondéré par la durée) : ~0.9 très sûr, ~0.4 douteux
    lp = sum(s.avg_logprob * max(s.end - s.start, 0.01) for s in segments) / duree
    return texte, float(np.exp(lp))


# ----------------------------------------------------------------------------------------------
# Moteur 2 : Gemini (comprend l'audio directement)
# ----------------------------------------------------------------------------------------------
def _gemini(audio: np.ndarray) -> str:
    from google.genai import types
    import llm as _llm                       # réutilise la clé et la liste de modèles de secours de llm.py
    partie = types.Part.from_bytes(data=_wav_bytes(audio), mime_type="audio/wav")
    config = types.GenerateContentConfig(max_output_tokens=2048, temperature=0.0)
    derniere = None
    for modele in _llm.MODELES:
        try:
            r = _llm.client.models.generate_content(model=modele, contents=[PROMPT_GEMINI, partie], config=config)
            return (r.text or "").strip().replace("[vide]", "").strip()
        except Exception as e:  # noqa: BLE001
            derniere = e
            print(f"[stt] Gemini {modele} : {type(e).__name__} : {str(e)[:120]}", flush=True)
    raise RuntimeError(f"Gemini audio indisponible : {derniere}")


# ----------------------------------------------------------------------------------------------
# Interface utilisée par app.py
# ----------------------------------------------------------------------------------------------
def transcrire_detail(chemin_audio: str, langue: str = "ar-fr") -> Resultat:
    """`langue` est gardé pour compatibilité avec app.py (le prompt gère déjà arabe + mots français)."""
    t0 = time.time()
    audio = _lire_audio(chemin_audio)
    duree = audio.size / SR
    if duree < DUREE_MIN:
        return Resultat(code="trop_court", niveau="faible", temps_calcul=time.time() - t0)
    if float(np.max(np.abs(audio))) < 0.003:
        return Resultat(code="vide", niveau="faible", temps_calcul=time.time() - t0)
    code = "ok"
    if duree > DUREE_MAX:
        audio, code = audio[: int(DUREE_MAX * SR)], "tronque"
    audio = _nettoyer(audio)

    texte, confiance, moteur = "", None, ""
    if MOTEUR in ("gemini", "gemini_puis_whisper"):
        try:
            texte, moteur = _gemini(audio), "gemini"
        except Exception as e:  # noqa: BLE001
            print(f"[stt] {e}", flush=True)
            if MOTEUR == "gemini":
                raise
    if not texte and MOTEUR != "gemini":
        texte, confiance = _whisper(audio)
        moteur = "whisper"

    texte = _corriger(texte)
    if not texte:
        return Resultat(code="pas_de_parole", niveau="faible", temps_calcul=time.time() - t0, moteur=moteur)
    if confiance is None:                    # Gemini ne donne pas de score
        niveau = "moyenne"
    else:
        niveau = "haute" if confiance >= 0.70 else "moyenne" if confiance >= 0.50 else "faible"
    return Resultat(texte, niveau, code, confiance, time.time() - t0, moteur)


def transcrire(chemin_audio: str, langue: str = "ar-fr") -> str:
    return transcrire_detail(chemin_audio, langue).texte


if __name__ == "__main__":
    import sys
    r = transcrire_detail(sys.argv[1])
    print(f"[{r.moteur}] ({r.niveau}, confiance={r.confiance}) {r.texte}")