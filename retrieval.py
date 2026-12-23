# retrieval.py — la recherche d'articles : e5 (sens) + BM25 (mots exacts), fusionnés par RRF
#
# - e5 (dense) comprend le sens, mais se laisse attirer par les mots très fréquents (ex : « الطلاق »).
# - BM25 (lexical) retrouve les mots exacts de la loi (ex : « النفقة على الأبناء », « بنات الصلب »).
# - RRF (Reciprocal Rank Fusion) combine les deux classements.
# Mode choisi avec la variable RETRIEVAL : hybride (par défaut), dense (ancien comportement) ou bm25.
import json
import math
import os
import re
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

MODELE = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-base")   # doit être le MÊME que dans build_index.py
MODE = os.getenv("RETRIEVAL", "hybride").strip().lower()

_model = SentenceTransformer(MODELE)
_emb = np.load("data/embeddings.npy")
_articles = json.load(open("data/articles_indexes.json", encoding="utf-8"))

# ---------------------------------------------------------------------------------------------
# BM25 maison (aucune bibliothèque en plus)
# ---------------------------------------------------------------------------------------------
_STOP_BRUT = """في من على الى الي عن ان انه انها ما هل كيف هو هي هذا هذه ذلك التي الذي الذين اذا او ثم قد لا لم لن كان كانت يكون تكون
كل بعد قبل عند مع حتى اي ايضا بين بها به له لها لهم عليه عليها فيه فيها منه منها وهو وهي وان وما ولا ولم بان كما اذ"""


def _normaliser(texte: str) -> str:
    t = re.sub(r"[\u064B-\u0652\u0640]", "", texte)            # voyelles brèves et tatwil
    return (t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
             .replace("ى", "ي").replace("ة", "ه"))


_STOP = set(_normaliser(_STOP_BRUT).split())
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_MOTS = re.compile(r"[\u0621-\u064A]+")


def _tokens(texte: str) -> list:
    t = _normaliser(texte)
    sortie = []
    for w in _MOTS.findall(t):
        for p in _PREFIXES:                                     # on retire l'article « ال » et les préfixes courants
            if w.startswith(p) and len(w) - len(p) >= 3:
                w = w[len(p):]
                break
        if len(w) >= 2 and w not in _STOP:
            sortie.append(w)
    return sortie


_docs = [Counter(_tokens(a["texte"])) for a in _articles]
_longueurs = np.array([sum(c.values()) for c in _docs], dtype=float)
_moy = _longueurs.mean() if len(_longueurs) else 1.0
_df = Counter(w for c in _docs for w in c)
_N = len(_docs)


def _bm25(query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    scores = np.zeros(_N)
    for w in set(_tokens(query)):
        n = _df.get(w, 0)
        if not n:
            continue
        idf = math.log(1 + (_N - n + 0.5) / (n + 0.5))
        for i, c in enumerate(_docs):
            f = c.get(w, 0)
            if f:
                scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * _longueurs[i] / _moy))
    return scores


_par_numero = {a["numero"]: a for a in _articles}


def get_article(numero: str):
    """Renvoie l'article de ce numéro (ex : '187' ou '53 مكرر') au même format que search(), ou None s'il n'existe pas dans l'index."""
    a = _par_numero.get(str(numero).strip())
    if not a:
        return None
    return {"numero": a["numero"], "texte": a["texte"], "score": 0.0, "cos": 0.0, "recouvrement": 0}


def _rangs(scores: np.ndarray, n: int = 20) -> list:
    return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]


def search(query: str, k: int = 5):
    """Renvoie les k articles les plus pertinents pour la question.
    Chaque article : numero, texte, score (RRF en mode hybride),
    cos (cosinus e5) et recouvrement (nombre d'articles communs entre le top 5 e5 et le top 5 BM25 :
    faible = les deux moteurs ne sont pas d'accord = recherche fragile ; même valeur pour tous les articles de la liste)."""
    q = _model.encode("query: " + query, normalize_embeddings=True)   # e5 : préfixe « query: » pour les questions
    dense = _emb @ q                                                   # similarité cosinus (vecteurs normalisés)
    lex = _bm25(query)
    top_dense = [int(i) for i in np.argsort(-dense)[:5]]
    recouvrement = len(set(top_dense) & set(_rangs(lex)[:5]))
    if MODE == "dense":
        ordre = [int(i) for i in np.argsort(-dense)[:k]]
        scores = dense
    elif MODE == "bm25":
        ordre = [int(i) for i in np.argsort(-lex)[:k]]
        scores = lex
    else:                                                              # hybride : RRF des deux classements
        fusion = {}
        for liste in (_rangs(dense), _rangs(lex)):
            for rang, i in enumerate(liste):
                fusion[i] = fusion.get(i, 0.0) + 1.0 / (60 + rang)
        ordre = sorted(fusion, key=fusion.get, reverse=True)[:k]
        scores = np.array([fusion.get(i, 0.0) for i in range(_N)])
    return [{"numero": _articles[i]["numero"], "texte": _articles[i]["texte"],
             "score": float(scores[i]), "cos": float(dense[i]), "recouvrement": recouvrement} for i in ordre]


if __name__ == "__main__":
    for a in search("ما هي شروط الزواج؟"):
        print(a["numero"], round(a["score"], 3), round(a["cos"], 3), a["recouvrement"], a["texte"][:80])