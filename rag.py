# rag.py — le chatbot complet, avec mémoire : comprendre -> chercher -> répondre
from normalize import normalize, requete_de
from retrieval import search
from llm import llm
import os
import memoire as mem

# modèle plus fort pour écrire la réponse (optionnel) : GEMINI_MODEL_REPONSE=gemini-3.6-flash dans .env
MODELE_REPONSE = os.getenv("GEMINI_MODEL_REPONSE", "").strip() or None

SYSTEM = """Tu es un assistant d'information sur le Code du statut personnel tunisien (مجلة الأحوال الشخصية).
Règles :
1. Réponds UNIQUEMENT à partir des articles fournis. N'invente rien et n'ajoute aucune règle qui n'est pas dans ces articles.
2. Si les articles ne permettent pas de répondre, dis-le clairement (en tounsi) et conseille de voir un avocat ou le tribunal.
3. Réponds en dialecte tunisien, dans la même écriture que l'utilisateur : lettres arabes -> tounsi en lettres arabes ; arabizi -> tounsi en arabizi (lettres latines et chiffres, AUCUNE lettre arabe, et cite les articles ainsi : (fasl 31) ; pour « 53 مكرر » écris (fasl 53 mokarar)) ; mélange avec le français -> tu peux mélanger. Phrases courtes et simples, pas d'arabe littéraire compliqué. Explique avec tes mots : ne recopie pas le texte de l'article.
4. Cite le numéro de chaque article utilisé, par exemple (الفصل 23).
5. Réponse courte : 10 phrases au maximum. Ne termine pas par un avertissement (il est ajouté automatiquement).
6. Si un historique de conversation est fourni, la nouvelle question en est probablement la suite : tiens-en compte et ne répète pas ce que tu as déjà dit. L'historique sert à comprendre la question, jamais de source de règles : les règles viennent uniquement des articles.
7. Pose une question de précision seulement si une information manquante change vraiment la réponse (par exemple l'âge des enfants pour la durée de la nafa9a). Donne d'abord ce que disent les articles, puis une seule question courte et directement liée au sujet. Sinon, n'en pose pas."""


ECRITURES = {
    "arabe": "lettres arabes (tounsi écrit en lettres arabes)",
    "arabizi": "arabizi : lettres latines et chiffres uniquement, AUCUNE lettre arabe",
    "mixte": "mélange tounsi et français",
}


AVERTISSEMENTS = {
    "arabe": "هاذي معلومة عامة موش استشارة قانونية.",
    "arabizi": "Hedhi ma3louma 3amma, mouch istichara 9anounia.",
    "mixte": "Hedhi information générale, mouch conseil juridique.",
}


def avertissement(ecriture=None) -> str:
    """Phrase fixe ajoutée en bas de chaque réponse (plus fiable que de la laisser écrire par le modèle)."""
    return AVERTISSEMENTS.get(ecriture, AVERTISSEMENTS["mixte"])


def construire_prompt(question: str, articles: list, historique=None, ecriture=None) -> str:
    contexte = "\n\n".join(f"الفصل {a['numero']} : {a['texte']}" for a in articles)
    hist = f"Historique de la conversation :\n{mem.formater(historique)}\n\n" if historique else ""
    ecr = f"Écriture à utiliser pour ta réponse : {ECRITURES[ecriture]}\n" if ecriture in ECRITURES else ""
    return f"{hist}Question de l'utilisateur : {question}\n{ecr}\nArticles de la Majalla :\n{contexte}"


def repondre(question: str, vocal: bool = False, k: int = 5, historique=None) -> dict:
    n = normalize(question, vocal, historique)                              # 1. comprendre (avec la mémoire)
    articles = search(requete_de(n), k)                                     # 2. chercher
    articles = mem.fusionner_articles(articles, n, historique, k)           #    + articles du tour précédent si c'est une suite
    prompt = construire_prompt(question, articles, historique, n.get("ecriture"))
    reponse = llm(SYSTEM, prompt, max_tokens=3500, modele=MODELE_REPONSE)    # 3. répondre
    reponse = reponse.rstrip() + "\n\n" + avertissement(n.get("ecriture"))
    return {"comprise": n, "articles": articles, "reponse": reponse,
            "tour": mem.nouveau_tour(question, n, reponse, articles)}


if __name__ == "__main__":
    # test dans le terminal : python rag.py    (tape "nouveau" pour repartir d'une conversation vide)
    historique = []
    while True:
        q = input("\nQuestion (vide pour quitter, 'nouveau' pour une nouvelle conversation) : ").strip()
        if not q:
            break
        if q.lower() == "nouveau":
            historique = []
            print("--- nouvelle conversation ---")
            continue
        r = repondre(q, historique=historique)
        historique = mem.ajouter(historique, r["tour"])
        print("\nCompris :", r["comprise"]["arabe_standard"], "| suite :", r["comprise"]["suite"])
        print("Mots-clés :", " ، ".join(r["comprise"]["mots_cles"]))
        print("Articles :", [a["numero"] for a in r["articles"]])
        print("\n" + r["reponse"])