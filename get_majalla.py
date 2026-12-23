# get_majalla.py
import re, json, requests
from bs4 import BeautifulSoup

URL = "https://www.mohamah.net/law/?p=40449"
html = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
soup = BeautifulSoup(html, "html.parser")
text = soup.get_text("\n")

# garder seulement le corps de la Majalla
text = text[text.find("بسم الله الرحمن الرحيم"):text.find("اعادة نشر بواسطة")]
open("data/majalla.txt", "w", encoding="utf-8").write(text)   # sauvegarde brute

# enlever les notes "(نقح بالقانون عدد ...)" et nettoyer les espaces
text = re.sub(r"\(\s*(?:نقح|تقح|أضيف|تقع)[^)]*\)", " ", text)
text = re.sub(r"[ \t]+", " ", text)

# découpage : on ne garde un "الفصل N" que s'il suit l'ordre des numéros
# (ça évite de couper sur les renvois comme "الفصل 53 من القانون الجنائي")
pat = re.compile(r"الفصل\s+(الأول|\d+)(\s+مكرر)?")
bornes, last = [], 0
for m in pat.finditer(text):
    n = 1 if m.group(1) == "الأول" else int(m.group(1))
    mk = bool(m.group(2))
    debut_ligne = m.start() == 0 or text[m.start() - 1] == "\n"
    if mk:
        ok = (n == last)
    else:
        ok = (n == last + 1) or (debut_ligne and last < n <= last + 5)
    if ok:
        bornes.append((m.start(), m.end(), f"{n} مكرر" if mk else str(n)))
        if not mk:
            last = n

articles = []
for i, (s, e, num) in enumerate(bornes):
    fin = bornes[i + 1][0] if i + 1 < len(bornes) else len(text)
    corps = text[e:fin].strip()
    articles.append({"numero": num, "texte": corps})

json.dump(articles, open("data/articles.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

nums = {a["numero"] for a in articles}
print(len(articles), "articles")
print("manquants :", [i for i in range(1, 214) if str(i) not in nums])
print("très courts :", [a["numero"] for a in articles if len(a["texte"]) < 30])
