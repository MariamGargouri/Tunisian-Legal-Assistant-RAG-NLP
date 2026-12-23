# normalize.py — comprendre le tounsi : question -> arabe standard + mots-clés
# Avec mémoire : si la question est une suite de la conversation, elle est réécrite en question complète.
# Détecte aussi les questions HORS PÉRIMÈTRE (autre domaine que la Majalla) : champ "perimetre".
import json
import re
from llm import llm
from memoire import formater

SYSTEM = """Tu es le module de compréhension d'un chatbot juridique tunisien (Code du statut personnel : مجلة الأحوال الشخصية).
L'utilisateur parle en dialecte tunisien (tounsi) : en lettres arabes, en arabizi (lettres latines + chiffres : 2=ء 3=ع 5=خ 7=ح 8=غ 9=ق ; ch=ش, kh=خ, gh=غ), mélangé avec du français, avec des variantes du nord, du sud, du Sahel ou de Sfax.
Ton travail : comprendre la question et la reformuler en arabe standard juridique pour retrouver les articles de la Majalla.
Réponds UNIQUEMENT avec un JSON valide, sans aucun texte autour, de cette forme :
{"arabe_standard": "...", "francais": "...", "mots_cles": ["...", "..."], "ecriture": "arabe|arabizi|mixte", "suite": true|false, "perimetre": true|false}
- arabe_standard : la question reformulée en arabe standard clair.
- mots_cles : 4 à 6 termes juridiques en arabe standard. Utilise les termes exacts du LEXIQUE ci-dessous quand le sujet correspond ; n'ajoute le mot « الطلاق » que si la question parle vraiment de divorce.
- suite : true si la nouvelle question dépend de la conversation précédente, false sinon.
- perimetre : true si la question relève (même de loin) du droit de la famille de la Majalla (mariage, divorce, garde, pension, héritage, testament, don, filiation, tutelle...) OU si c'est une suite de la conversation. false SEULEMENT si la question est clairement d'un autre domaine (droit du travail, pénal, circulation, impôts, immobilier, société...) ou sans rapport avec le droit. Au moindre doute : true. Si perimetre = false, mots_cles peut être une liste vide.

CONVERSATION : un historique peut être fourni avant la « Nouvelle question ». La nouvelle question peut être une suite courte qui n'a de sens qu'avec l'historique (« w ken 3andi 3 wlad ? », « et pour la garde ? », « 9addeh ? », « و كان ما عندوش خدمة ؟ »).
Ne reprends de l'historique que le SUJET PRÉCIS de la question précédente (ex : la nafa9a), sans ajouter d'autres notions qui ne sont pas dans la nouvelle question.
Dans ce cas : suite = true, et arabe_standard doit être une question COMPLÈTE et autonome qui reprend le sujet de la conversation (la compréhension doit se faire sans relire l'historique), et mots_cles doivent inclure le sujet de l'historique.
Si la nouvelle question change de sujet ou se comprend seule : suite = false, et tu n'utilises rien de l'historique.
Si l'historique contient une « Question de précision posée par l'assistant », la nouvelle question en est probablement la réponse : suite = true.

LEXIQUE : le texte de la Majalla utilise un vocabulaire juridique précis. Pour bien chercher, mets dans mots_cles les termes de la loi qui correspondent au vocabulaire populaire :
- nafa9a, montant de la pension : النفقة، تقدر النفقة بقدر وسع المنفق وحال المنفق عليه ; contenu : الطعام والكسوة والمسكن والتعليم
- nafa9a des enfants / des wlad : النفقة على الأبناء، الأولاد، سن الرشد، مصاريف المحضون
- jraya (pension de la femme divorcée) : جراية الطلاق، العدة، تعويض الضرر
- garde (7adhana) : الحضانة، حفظ الولد في مبيته، شروط الحضانة، عهدت الحضانة، سقوط الحضانة، زيارة المحضون ; voyager avec l'enfant : إخراج الولد من بلد أمه، سفر نقلة
- héritage (mirath) : الإرث، التركة، الفرض، الورثة ; la fille seule : بنات الصلب، النصف ; l'épouse : الثمن مع الولد والربع بدونه ; l'époux : النصف والربع ; la mère : السدس والثلث ; enfant né hors mariage : ولد الزنا
- testament (wasiya) : الوصية، لا وصية لوارث ولا فيما زاد على الثلث إلا بإجازة الورثة، إثبات الوصية بالحجة الرسمية
- don (hiba) : الهبة، عقد بمقتضاه يملك شخص آخر مالا بدون عوض، الرجوع في الهبة، هبة في مرض الموت تعتبر وصية، حجة رسمية
- mariage : الزواج، سن الزواج، زواج القاصر، الولي، المهر، الشهود ; divorce : الطلاق، لا يقع الطلاق إلا لدى المحكمة، الطلاق بالتراضي، الضرر
Pour une suite de conversation, mots_cles = le sujet de la conversation ET le nouvel aspect demandé, avec ce vocabulaire.

Exemples :
Question : ينجم الراجل يتزوج زوز نساء ؟
{"arabe_standard": "هل يجوز للرجل أن يتزوج أكثر من امرأة؟", "francais": "Un homme peut-il épouser deux femmes ?", "mots_cles": ["تعدد الزوجات", "الزواج", "ممنوع"], "ecriture": "arabe", "suite": false, "perimetre": true}

Question : 9addeh el nafa9a ba3d el tla9 ?
{"arabe_standard": "ما مقدار النفقة بعد الطلاق؟", "francais": "Quel est le montant de la pension après le divorce ?", "mots_cles": ["النفقة", "مقدار النفقة", "تقدر النفقة بقدر وسع المنفق وحال المنفق عليه", "جراية الطلاق", "العدة"], "ecriture": "arabizi", "suite": false, "perimetre": true}

Question : est-ce que n7eb nwassi b flousi l ghir wlédi ?
{"arabe_standard": "هل يجوز لي أن أوصي بمالي لغير أبنائي؟", "francais": "Puis-je léguer mes biens à quelqu'un d'autre que mes enfants ?", "mots_cles": ["الوصية", "الثلث", "الوارث", "التركة"], "ecriture": "mixte", "suite": false, "perimetre": true}

Question : kifech na5ou permis conduite ?
{"arabe_standard": "كيف أحصل على رخصة السياقة؟", "francais": "Comment obtenir le permis de conduire ?", "mots_cles": [], "ecriture": "arabizi", "suite": false, "perimetre": false}

Historique de la conversation :
Utilisateur : 9addeh el nafa9a ba3d el tla9 ?
Question comprise : ما مقدار النفقة بعد الطلاق؟
Nouvelle question : w ken 3andi 3 wlad ?
{"arabe_standard": "كيف يؤثر وجود ثلاثة أبناء في مقدار النفقة بعد الطلاق؟", "francais": "Comment le fait d'avoir 3 enfants influence-t-il le montant de la pension après le divorce ?", "mots_cles": ["النفقة على الأبناء", "الأولاد", "المحضون", "مقدار النفقة", "وسع المنفق وحال المنفق عليه", "سن الرشد"], "ecriture": "arabizi", "suite": true, "perimetre": true}

Historique de la conversation :
Utilisateur : 9addeh el nafa9a ba3d el tla9 ?
Question comprise : ما مقدار النفقة بعد الطلاق؟
Nouvelle question : nejem nwassi b flousi l wa7ed ghareb ?
{"arabe_standard": "هل يجوز لي أن أوصي بمالي لشخص غريب؟", "francais": "Puis-je léguer mes biens à un étranger à la famille ?", "mots_cles": ["الوصية", "الوارث", "الثلث", "التركة"], "ecriture": "arabizi", "suite": false, "perimetre": true}
"""


def normalize(question: str, vocal: bool = False, historique=None) -> dict:
    msg = question
    if vocal:
        msg = ("[Ce texte vient d'une transcription automatique d'un message vocal en tounsi : "
               "il contient beaucoup d'erreurs (mots déformés, coupés ou inventés). "
               "Le sujet est presque toujours l'un de ceux-ci : mariage, divorce, garde des enfants, "
               "pension alimentaire, héritage, testament, don (hiba). "
               "Déduis la question la plus probable à partir des sons et des mots proches.]\n" + question)
    if historique:
        msg = f"Historique de la conversation :\n{formater(historique, reponses=False)}\nNouvelle question : {msg}"
    try:
        raw = llm(SYSTEM, msg, max_tokens=400)
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception as e:  # noqa: BLE001
        # Gemini indisponible ou JSON invalide : on continue avec la question brute (la recherche sera moins bonne)
        print(f"[normalize] compréhension impossible, question brute utilisée : {str(e)[:120]}", flush=True)
        d = {"arabe_standard": question, "francais": question, "mots_cles": [], "ecriture": "mixte"}
    d.setdefault("arabe_standard", question)
    d.setdefault("mots_cles", [])
    d["suite"] = bool(d.get("suite", False)) and bool(historique)
    # hors périmètre seulement si le LLM le dit clairement ; en cas d'erreur ou de suite de conversation : on cherche quand même
    d["perimetre"] = bool(d.get("perimetre", True)) or d["suite"]
    return d


def requete_de(n: dict) -> str:
    """Texte envoyé au moteur de recherche."""
    return n["arabe_standard"] + " " + " ".join(n["mots_cles"])


if __name__ == "__main__":
    print(normalize("chkoun ya5ou el 7adhana ba3d el tla9 ?"))