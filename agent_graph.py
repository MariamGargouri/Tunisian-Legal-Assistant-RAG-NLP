# agent_graph.py — le même chatbot, mais avec un graphe CONDITIONNEL (LangGraph)
#
#   START -> comprendre --[hors périmètre]--------------------------> refuser ------------┐
#                │                                                                        │
#                └--[dans le périmètre]--> chercher --[résultats faibles, 1re fois]--> reformuler
#                                              ▲                                      │
#                                              └──────────────────────────────────────┘ (boucle, 1 fois max)
#                                              │ [résultats OK, ou déjà reformulé]
#                                              ▼
#                                          repondre --[info manquante]--> preciser --┐
#                                              │ [réponse complète]                  │
#                                              └──────────────────────────► memoriser ◄┘◄── (refuser)
#                                                                              │
#                                                                             END
#
# Test dans le terminal :  python agent_graph.py
import json
import operator
import os
import re
import uuid
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

import memoire as mem
from llm import llm
from normalize import normalize, requete_de
from rag import MODELE_REPONSE, SYSTEM, avertissement, construire_prompt
from retrieval import get_article, search

# Une recherche est jugée "faible" (-> reformulation) si l'un des deux signaux est mauvais.
# Valeurs choisies avec calibrer_seuil.py sur data/test.json (à revérifier sur le groupe "final").
SEUIL_COS = float(os.getenv("SEUIL_COS", "0.82"))          # cosinus e5 du meilleur article : en dessous = vraiment mauvais
SEUIL_RECOUV = int(os.getenv("SEUIL_RECOUV", "1"))         # articles communs aux top 5 de e5 et BM25 : <= seuil = les 2 moteurs ne sont pas d'accord
MAX_REFORMULATIONS = 1      # nombre de nouvelles recherches autorisées par question
NB_AJOUTS = 2               # articles de la 2e recherche ajoutés à ceux de la 1re (la 1re n'est jamais réduite)
DEFAULT_K = int(os.getenv("K_ARTICLES", "7"))   # articles envoyés au LLM (7 > 5 : evaluate_reformulation.py a mesuré 47/51 contre 44/51)
N_HIST = 5                  # nombre de tours récents envoyés aux prompts (la mémoire LangGraph garde tout)


# ---------------------------------------------------------------------------------------------
# 1. L'état
# ---------------------------------------------------------------------------------------------
class Etat(TypedDict, total=False):
    question: str
    vocal: bool
    k: int
    tours: Annotated[list, operator.add]   # LA MÉMOIRE (ajoute chaque nouveau tour)
    comprise: dict                         # sortie de normalize (avec "perimetre")
    requete_alt: str                       # requête de la 2e recherche (après reformulation)
    tentatives: int                        # nombre de reformulations déjà faites pour CETTE question
    candidats: list                        # articles trouvés (toutes recherches de ce tour, sans les articles du tour précédent)
    cos_max: float                         # meilleur cosinus e5 de la dernière recherche
    recouvrement: int                      # accord e5 / BM25 de la dernière recherche (0 à 5)
    faible: bool                           # la dernière recherche est-elle jugée faible ? (déclenche la reformulation)
    articles: list                         # articles envoyés au LLM
    corps: str                             # réponse sans question de précision ni avertissement
    question_precision: str                # question de précision éventuelle
    articles_utilises: list                # fousoul réellement utilisés (vérifiés)
    reponse: str                           # réponse finale


# ---------------------------------------------------------------------------------------------
# 2. Prompts propres à ce graphe
# ---------------------------------------------------------------------------------------------
SYSTEM_JSON = SYSTEM + """

FORMAT DE SORTIE : réponds UNIQUEMENT avec un JSON valide, sans texte autour :
{"reponse": "...", "articles_utilises": ["31", "53 مكرر"], "question_precision": ""}
- reponse : ta réponse (règles ci-dessus), SANS la question de précision (elle va dans question_precision).
- articles_utilises : numéros EXACTS (comme dans « الفصل N ») des seuls articles sur lesquels ta réponse s'appuie. Liste vide si aucun.
- question_precision : la question courte de la règle 7, dans la même écriture que la réponse. Elle doit porter sur une information ABSENTE de la question (âge, nombre, statut...) qui change vraiment la réponse. Si ta réponse couvre déjà tous les cas, ou si la question serait seulement de la curiosité : chaîne vide "".
- Dans reponse, cite UNIQUEMENT des numéros d'articles présents dans la liste « Articles de la Majalla » fournie. Si l'information n'est pas dans ces articles, ne l'affirme pas et ne cite aucun autre numéro."""

NOTE_FAIBLE = ("\n\nNOTE : la recherche n'a pas trouvé d'article clairement lié à la question. "
               "Si aucun des articles ci-dessus ne permet de répondre, dis-le (règle 2), "
               "n'utilise AUCUNE autre connaissance, et mets articles_utilises à [].")

SYSTEM_REFORMULER = """Tu aides un moteur de recherche dans le Code du statut personnel tunisien (مجلة الأحوال الشخصية).
Une première recherche n'a pas trouvé d'article pertinent. On te donne la question et les mots-clés déjà essayés.
Propose une AUTRE formulation : arabe standard juridique, avec d'AUTRES mots-clés (synonymes, termes exacts utilisés par la loi, autre angle du même sujet).
Réponds UNIQUEMENT avec un JSON : {"arabe_standard": "...", "mots_cles": ["...", "..."]}  (4 à 6 mots-clés)"""

REFUS = {
    "arabe": "سامحني، هاذا موش من اختصاصي. أنا نجاوب برك على مجلة الأحوال الشخصية : الزواج، الطلاق، الحضانة، النفقة، الإرث، الوصية والهبة. على المواضيع الأخرى الأحسن تسأل محامي.",
    "arabizi": "Sa7ni, hedha mouch men ikhtissassi. Ena nrad barka 3ala Majalat el A7wel ech-Chakhsia : zawej, tla9, 7adhana, nafa9a, mirath, wasiya w hiba. 3al mawadhi3 el okhra, el a7sen tsa2el avocat.",
    "mixte": "Sa7ni, hedha mouch men ikhtissassi. Ena nrad barka 3ala la Majalla (mariage, divorce, 7adhana, nafa9a, héritage, testament, don). Pour les autres sujets, el a7sen tsa2el avocat.",
}


def _hist(etat: Etat) -> list:
    return (etat.get("tours") or [])[-N_HIST:]


def _extraire_json(brut: str) -> dict:
    return json.loads(re.search(r"\{.*\}", brut, re.S).group(0), strict=False)


# ---------------------------------------------------------------------------------------------
# 3. Les nœuds
# ---------------------------------------------------------------------------------------------
def comprendre(etat: Etat) -> dict:
    n = normalize(etat["question"], etat.get("vocal", False), _hist(etat))
    # IMPORTANT : l'état d'une conversation est conservé d'un tour à l'autre (checkpointer).
    # On remet donc à zéro tout ce qui concerne UNE question, sinon on réutiliserait les valeurs du tour précédent.
    return {"comprise": n, "tentatives": 0, "requete_alt": "", "candidats": [], "articles": [],
            "cos_max": 0.0, "recouvrement": 5, "faible": False, "corps": "", "question_precision": "",
            "articles_utilises": [], "reponse": ""}


def refuser(etat: Etat) -> dict:
    """Hors périmètre : message fixe (0 appel LLM), dans l'écriture de l'utilisateur."""
    ecriture = etat["comprise"].get("ecriture")
    return {"reponse": REFUS.get(ecriture, REFUS["mixte"]), "articles": [], "articles_utilises": []}


def _union(anciens: list, nouveaux: list, k: int) -> list:
    """1re recherche : les k premiers articles. 2e recherche : on GARDE les articles de la 1re
    et on ajoute au plus NB_AJOUTS articles nouveaux (une reformulation ne peut donc pas dégrader un bon résultat)."""
    if not anciens:
        return nouveaux[:k]
    vus = {a["numero"] for a in anciens}
    return anciens + [a for a in nouveaux if a["numero"] not in vus][:NB_AJOUTS]


def chercher(etat: Etat) -> dict:
    k, n = etat.get("k", DEFAULT_K), etat["comprise"]
    requete = etat.get("requete_alt") or requete_de(n)
    trouves = search(requete, k)
    candidats = _union(etat.get("candidats", []), trouves, k)
    cos_max = max((a["cos"] for a in trouves), default=0.0)
    recouvrement = trouves[0]["recouvrement"] if trouves else 0
    faible = cos_max < SEUIL_COS or recouvrement <= SEUIL_RECOUV
    # + articles du tour précédent si c'est une suite (la place des articles ajoutés par la reformulation est réservée)
    place = k + etat.get("tentatives", 0) * NB_AJOUTS
    articles = mem.fusionner_articles(candidats, n, _hist(etat), place)
    return {"candidats": candidats, "articles": articles, "cos_max": cos_max,
            "recouvrement": recouvrement, "faible": faible}


def reformuler(etat: Etat) -> dict:
    n = etat["comprise"]
    msg = (f"Question de l'utilisateur : {etat['question']}\n"
           f"Question comprise : {n.get('arabe_standard', '')}\n"
           f"Mots-clés déjà essayés : {' ، '.join(n.get('mots_cles', []))}")
    requete = ""
    try:
        d = _extraire_json(llm(SYSTEM_REFORMULER, msg, max_tokens=400))
        requete = d["arabe_standard"] + " " + " ".join(d.get("mots_cles", []))
    except Exception as e:  # noqa: BLE001
        print(f"[reformuler] échec, on refait la même recherche : {str(e)[:120]}", flush=True)
    return {"requete_alt": requete, "tentatives": etat.get("tentatives", 0) + 1}


# --- Vérification des citations DANS LE TEXTE de la réponse (ex : « (fasl 31 w 53 mokarar) » ou « (الفصل 23) ») ---
_CITATION = re.compile(r"(?:fasl|fosoul|fousoul|الفصل|الفصول|فصل)\s+([^)\n.؛;]*)", re.I)
_NUMERO = re.compile(r"(\d+)(\s*(?:mou?k\w*|مكرر))?", re.I)


def citations_du_texte(texte: str) -> list:
    """Numéros d'articles cités dans un texte, au format des numéros de l'index : ['31', '53 مكرر']."""
    trouves = []
    for bloc in _CITATION.findall(texte):
        for num, mk in _NUMERO.findall(bloc):
            trouves.append(f"{num} مكرر" if mk.strip() else num)
    return list(dict.fromkeys(trouves))


def retirer_phrases_invalides(texte: str, invalides: set) -> str:
    """Supprime les phrases qui citent un article non fourni (une affirmation non fondée ne doit pas rester)."""
    phrases = re.split(r"(?<=[.!?؟])\s+", texte)
    return " ".join(p for p in phrases if not (set(citations_du_texte(p)) & invalides)).strip()


def _lire_reponse(brut: str):
    """Extrait (corps, articles_declares, question_precision) du JSON du LLM ; texte brut si le JSON est invalide."""
    try:
        d = _extraire_json(brut)
        corps = str(d.get("reponse", "")).strip()
        cites = d.get("articles_utilises", [])
        cites = [str(x).strip() for x in cites] if isinstance(cites, list) else []
        precision = str(d.get("question_precision") or "").strip()
        if not corps:
            raise ValueError("réponse vide")
        return corps, cites, precision
    except Exception as e:  # noqa: BLE001
        print(f"[repondre] JSON invalide, texte brut utilisé : {str(e)[:120]}", flush=True)
        return brut.strip(), [], ""


def repondre(etat: Etat) -> dict:
    n, articles = etat["comprise"], list(etat["articles"])

    def prompt_pour(liste: list) -> str:
        p = construire_prompt(etat["question"], liste, _hist(etat), n.get("ecriture"))
        if etat.get("cos_max", 1.0) < SEUIL_COS:      # recherche vraiment mauvaise (pas seulement "fragile") : on prévient le LLM
            p += NOTE_FAIBLE
        return p

    corps, declares, precision = _lire_reponse(llm(SYSTEM_JSON, prompt_pour(articles), max_tokens=3500, modele=MODELE_REPONSE))
    valides = {a["numero"] for a in articles}
    invalides = set(citations_du_texte(corps)) - valides

    if invalides:
        # Le LLM cite un article qu'on ne lui a pas donné. S'il existe dans la Majalla, on le lui fournit (vrai texte)
        # et on regénère : la citation devient fondée. Sinon, on lui demande de réécrire sans.
        ajoutes = [a for a in (get_article(num) for num in sorted(invalides)) if a][:3]
        if ajoutes:
            articles += ajoutes
            valides = {a["numero"] for a in articles}
            print(f"[repondre] article(s) cité(s) récupéré(s) dans l'index : {[a['numero'] for a in ajoutes]}", flush=True)
        rappel = ("\n\nATTENTION : ta réponse précédente citait des articles qui n'étaient pas dans la liste. "
                  + (f"Les articles {[a['numero'] for a in ajoutes]} viennent d'être AJOUTÉS à la liste : utilise leur texte réel. " if ajoutes else "")
                  + "Réécris la réponse en n'utilisant QUE les articles de la liste ; si l'information n'y est pas, ne l'affirme pas.")
        corps, declares, precision = _lire_reponse(llm(SYSTEM_JSON, prompt_pour(articles) + rappel, max_tokens=3500, modele=MODELE_REPONSE))
        invalides = set(citations_du_texte(corps)) - valides
        if invalides:                              # toujours une citation non fondée : on supprime les phrases concernées
            print(f"[repondre] encore {sorted(invalides)} -> phrases supprimées", flush=True)
            corps = retirer_phrases_invalides(corps, invalides) or corps

    # fousoul affichés = ceux réellement cités dans le texte (et fournis) ; à défaut, ceux déclarés par le LLM
    utilises = [c for c in citations_du_texte(corps) if c in valides] or list(dict.fromkeys(c for c in declares if c in valides))
    return {"corps": corps, "question_precision": precision, "articles_utilises": utilises, "articles": articles,
            "reponse": corps + "\n\n" + avertissement(n.get("ecriture"))}


def preciser(etat: Etat) -> dict:
    """Ajoute la question de précision entre la réponse et l'avertissement."""
    n = etat["comprise"]
    reponse = etat["corps"] + "\n\n" + etat["question_precision"] + "\n\n" + avertissement(n.get("ecriture"))
    return {"reponse": reponse}


def memoriser(etat: Etat) -> dict:
    tour = mem.nouveau_tour(etat["question"], etat["comprise"], etat["reponse"], etat["articles"])
    tour["precision"] = etat.get("question_precision", "")     # pour que normalize comprenne la réponse de l'utilisateur
    tour["utilises"] = etat.get("articles_utilises", [])
    return {"tours": [tour]}


# ---------------------------------------------------------------------------------------------
# 4. Les décisions (arêtes conditionnelles)
# ---------------------------------------------------------------------------------------------
def apres_comprendre(etat: Etat) -> str:
    return "chercher" if etat["comprise"].get("perimetre", True) else "refuser"


def apres_chercher(etat: Etat) -> str:
    if etat.get("faible") and etat.get("tentatives", 0) < MAX_REFORMULATIONS:
        return "reformuler"
    return "repondre"


def apres_repondre(etat: Etat) -> str:
    return "preciser" if etat.get("question_precision") else "memoriser"


# ---------------------------------------------------------------------------------------------
# 5. Le graphe
# ---------------------------------------------------------------------------------------------
def construire_agent(checkpointer=None):
    g = StateGraph(Etat)
    for nom, fonction in (("comprendre", comprendre), ("refuser", refuser), ("chercher", chercher),
                          ("reformuler", reformuler), ("repondre", repondre),
                          ("preciser", preciser), ("memoriser", memoriser)):
        g.add_node(nom, fonction)

    g.add_edge(START, "comprendre")
    g.add_conditional_edges("comprendre", apres_comprendre, {"chercher": "chercher", "refuser": "refuser"})
    g.add_conditional_edges("chercher", apres_chercher, {"reformuler": "reformuler", "repondre": "repondre"})
    g.add_edge("reformuler", "chercher")                    # la boucle (limitée par MAX_REFORMULATIONS)
    g.add_conditional_edges("repondre", apres_repondre, {"preciser": "preciser", "memoriser": "memoriser"})
    g.add_edge("preciser", "memoriser")
    g.add_edge("refuser", "memoriser")
    g.add_edge("memoriser", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


agent = construire_agent()


def nouvelle_conversation() -> str:
    return uuid.uuid4().hex


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def poser(question: str, thread_id: str, vocal: bool = False, k: int = DEFAULT_K) -> dict:
    """État final : comprise, articles, articles_utilises, reponse, question_precision, tours..."""
    return agent.invoke({"question": question, "vocal": vocal, "k": k}, config=_config(thread_id))


def poser_etapes(question: str, thread_id: str, vocal: bool = False, k: int = DEFAULT_K):
    """Renvoie (nom_du_noeud, mise_a_jour) à chaque étape : on voit quel chemin le graphe a pris."""
    for evenement in agent.stream({"question": question, "vocal": vocal, "k": k},
                                  config=_config(thread_id), stream_mode="updates"):
        for noeud, maj in evenement.items():
            yield noeud, maj


def tours(thread_id: str) -> list:
    return agent.get_state(_config(thread_id)).values.get("tours", [])


if __name__ == "__main__":
    thread = nouvelle_conversation()
    while True:
        q = input("\nQuestion (vide pour quitter, 'nouveau' pour une nouvelle conversation) : ").strip()
        if not q:
            break
        if q.lower() == "nouveau":
            thread = nouvelle_conversation()
            print("--- nouvelle conversation ---")
            continue
        chemin = []
        for noeud, maj in poser_etapes(q, thread):
            chemin.append(noeud)
            if noeud == "comprendre":
                c = maj["comprise"]
                print("\n[comprendre] ", c["arabe_standard"], "| suite :", c["suite"], "| dans le périmètre :", c.get("perimetre", True))
                print("[mots-clés]  ", " ، ".join(c["mots_cles"]))
            elif noeud == "chercher":
                print(f"[chercher]    articles : {[a['numero'] for a in maj['articles']]} | cos max = {maj['cos_max']:.3f} | recouvrement = {maj['recouvrement']} | faible = {maj['faible']}")
            elif noeud == "reformuler":
                print("[reformuler]  nouvelle requête :", maj["requete_alt"][:100])
            elif noeud in ("repondre", "preciser", "refuser"):
                if noeud == "repondre":
                    print("[fousoul utilisés]", maj["articles_utilises"])
                if noeud != "repondre" or not maj["question_precision"]:   # sinon 'preciser' affichera la version complète
                    print("\n" + maj["reponse"])
            elif noeud == "memoriser":
                print(f"\n[memoriser]   {len(tours(thread))} tour(s) en mémoire")
        print("[chemin]     ", " -> ".join(chemin))