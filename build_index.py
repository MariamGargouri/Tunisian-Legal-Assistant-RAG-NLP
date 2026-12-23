# build_index.py — à lancer UNE fois (et à relancer si tu modifies articles.json)
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer

MODELE = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-base")  # plus léger : intfloat/multilingual-e5-small

articles = json.load(open("data/articles.json", encoding="utf-8"))
articles = [a for a in articles if len(a["texte"]) >= 15]   # on ignore les articles vides (seuil 15 : les articles 29 et 30 sont courts mais importants)
print(len(articles), "articles à indexer")

model = SentenceTransformer(MODELE)
textes = ["passage: " + a["texte"] for a in articles]       # e5 demande ce préfixe pour les documents
emb = model.encode(textes, normalize_embeddings=True, show_progress_bar=True, batch_size=16)

np.save("data/embeddings.npy", emb)
json.dump(articles, open("data/articles_indexes.json", "w", encoding="utf-8"), ensure_ascii=False)
print("OK : data/embeddings.npy et data/articles_indexes.json créés", emb.shape)