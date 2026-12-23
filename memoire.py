# memoire.py — mémoire de la conversation (utilisée par normalize.py, rag.py, agent_graph.py et app.py)
#
# Un "tour" = une question + sa réponse. L'historique est une liste de tours (les plus anciens d'abord).
# On ne garde que les MAX_TOURS derniers tours, pour ne pas envoyer trop de texte à Gemini.

MAX_TOURS = 20   # nombre de tours gardés en mémoire
MAX_REP = 350     # on garde seulement le début de chaque réponse dans le prompt
MAX_PROMPT = 20

def nouveau_tour(question: str, comprise: dict, reponse: str, articles: list) -> dict:
    """Résume un échange pour le garder en mémoire."""
    return {
        "q": question,
        "std": comprise.get("arabe_standard", question),
        "r": reponse,
        "articles": [{"numero": a["numero"], "texte": a["texte"]} for a in articles],
    }


def ajouter(historique, tour: dict) -> list:
    return (list(historique or []) + [tour])[-MAX_TOURS:]


def formater(historique, max_rep: int = MAX_REP, reponses: bool = True) -> str:
    """Historique sous forme de texte, à coller dans un prompt.
    reponses=False : seulement les questions de l'utilisateur et ce qui en a été compris (sans le texte des réponses).
    C'est ce qu'on donne à normalize.py : les mots secondaires des réponses (ex : « جراية الطلاق ») polluaient la recherche.
    Si l'assistant a posé une question de précision (champ "precision" du tour), on la garde : elle aide à comprendre la réponse de l'utilisateur."""
    lignes = []
    for t in historique or []:
        lignes.append(f"Utilisateur : {t['q']}")
        if reponses:
            lignes.append(f"Assistant : {t['r'][:max_rep]}")
        else:
            lignes.append(f"Question comprise : {t.get('std', t['q'])}")
            if t.get("precision"):
                lignes.append(f"Question de précision posée par l'assistant : {t['precision']}")
    return "\n".join(lignes)


def fusionner_articles(nouveaux: list, comprise: dict, historique, k: int = 5) -> list:
    """Si la question est une suite, on garde aussi 3 articles du tour précédent.
    (ex : après « nafa9a », la question « w ken 3andi 3 wlad ? » a encore besoin des articles sur la nafa9a)"""
    if not historique or not comprise.get("suite"):
        return nouveaux
    deja = {a["numero"] for a in nouveaux}
    anciens = [a for a in historique[-1].get("articles", [])[:3] if a["numero"] not in deja]
    return (nouveaux + anciens)[: k + 2]