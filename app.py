# app.py — interface web « نوّرني » : python app.py   puis   http://127.0.0.1:7860
#
# Interface en arabe tounsi, thème sombre, de droite à gauche, sur le modèle d'un chat juridique professionnel :
#   - colonne de gauche : à propos, « محادثة جديدة », liste des conversations (gardées dans le navigateur),
#     autres sujets à explorer, réglages ;
#   - zone principale : titre avec la balance tunisienne (emblème du drapeau : disque blanc, croissant et étoile rouges),
#     avertissement, exemples de questions au démarrage, puis le fil : question (carte) -> réponse -> sources (pastilles) ;
#   - barre de saisie en bas : texte + UNE icône de micro + bouton d'envoi. Le micro enregistre dans le navigateur
#     (clic = début, clic = fin), le son est converti en WAV 16 kHz puis transcrit : le texte apparaît dans la zone
#     de saisie et peut être corrigé avant l'envoi (envoi automatique en option) ;
#   - les articles sont des pastilles dépliables (texte de loi) ; ceux cités dans la réponse sont mis en avant ;
#   - compatible Gradio 5 et 6.
import base64
import html
import inspect
import json
import math
import os
import re
import tempfile
import time

import gradio as gr

import stt
import memoire as mem
from llm import llm
from normalize import normalize, requete_de
from rag import MODELE_REPONSE, SYSTEM, avertissement, construire_prompt  # mêmes consignes que dans le terminal : un seul endroit à modifier
from retrieval import search


# ----------------------------------------------------------------------------------------------
# Compatibilité : marche avec l'ancien stt.py (seulement transcrire) comme avec un stt.py plus riche
# (etat, precharger, transcrire_detail). Rien à changer dans stt.py.
# ----------------------------------------------------------------------------------------------
class _Res:
    def __init__(self, texte="", niveau="moyenne", code="ok", confiance=None, temps_calcul=0.0):
        self.texte, self.niveau, self.code = texte, niveau, code
        self.confiance, self.temps_calcul = confiance, temps_calcul


def _etat_stt() -> str:
    return stt.etat() if hasattr(stt, "etat") else "pret"


def _transcrire_detail(audio, langue):
    if hasattr(stt, "transcrire_detail"):
        return stt.transcrire_detail(audio, langue)
    t0 = time.time()
    texte = (stt.transcrire(audio) or "").strip()
    return _Res(texte=texte, niveau="moyenne" if texte else "faible",
                code="ok" if texte else "vide", confiance=None, temps_calcul=time.time() - t0)


# ==============================================================================================
# 1. Style (thème sombre)
# ==============================================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Tajawal:wght@400;500;700&display=swap');

body, gradio-app { background: #0E1117 !important; }
.gradio-container {
  --bleu: #6FA8E8; --bleu-fort: #2F6DB5; --encre: #E6E8EE; --fond: #0E1117; --carte: #171A22; --carte2: #1E222B;
  --lateral: #1A1D26; --trait: #2A2E39; --laiton: #B98A2E; --sourdine: #9AA3B2; --rouge: #E70013; --vert: #5CC08F;
  --body-background-fill: var(--fond); --background-fill-primary: var(--carte); --background-fill-secondary: var(--carte2);
  --body-text-color: var(--encre); --body-text-color-subdued: var(--sourdine);
  --block-background-fill: transparent; --block-border-color: transparent; --block-border-width: 0px; --block-shadow: none;
  --block-label-background-fill: transparent; --block-label-text-color: var(--sourdine); --block-title-text-color: var(--sourdine);
  --border-color-primary: var(--trait); --panel-background-fill: var(--carte);
  --input-background-fill: var(--carte2); --input-border-color: #3A4050; --input-border-color-focus: var(--bleu);
  --input-placeholder-color: #7F8898; --input-shadow: none; --input-shadow-focus: none;
  --button-primary-background-fill: var(--bleu-fort); --button-primary-background-fill-hover: #3A7CCB;
  --button-primary-text-color: #FFFFFF; --button-primary-border-color: var(--bleu-fort);
  --button-secondary-background-fill: var(--carte2); --button-secondary-background-fill-hover: #272C38;
  --button-secondary-text-color: var(--encre); --button-secondary-border-color: #3A4050;
  --checkbox-label-background-fill: var(--carte2); --checkbox-label-background-fill-hover: #272C38;
  --checkbox-label-background-fill-selected: #172539; --checkbox-label-text-color: var(--encre);
  --checkbox-label-text-color-selected: #FFFFFF; --checkbox-label-border-color: #3A4050;
  --checkbox-background-color: var(--carte2); --checkbox-border-color: #4A5568;
  color-scheme: dark;
  direction: rtl; font-family: 'Tajawal', 'Segoe UI', Tahoma, 'Noto Sans Arabic', sans-serif;
  background: var(--fond); color: var(--encre); max-width: 1500px !important; margin: 0 auto; padding: 0 !important;
}
.gradio-container footer { display: none !important; }
.gradio-container textarea, .gradio-container input[type=text] {
  unicode-bidi: plaintext; text-align: start; font-size: 1.08rem; line-height: 1.9; font-family: inherit;
}
.gradio-container button { font-family: inherit; }
.nu { background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; }
.cache { position: absolute !important; left: -9999px !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; opacity: 0 !important; pointer-events: none !important; }

/* ---- mise en page ---- */
#mise-en-page { gap: 0 !important; align-items: flex-start; }
#principal { flex: 1 1 0 !important; min-width: 0 !important; max-width: 940px; margin-inline: auto; padding: 18px 28px 0 !important; gap: 0 !important; }
#cote { flex: 0 0 310px !important; min-width: 280px !important; background: var(--lateral); padding: 26px 18px !important; gap: 12px !important;
  position: sticky; top: 0; align-self: flex-start; height: 100vh; overflow-y: auto; border-radius: 0 !important; }
#cote .apropos { color: #C3CAD6; line-height: 1.95; font-size: .98rem; }
.titre-cote { font-weight: 700; font-size: 1.02rem; color: #fff; margin: 6px 0 0; }
.sujet, #cote .bouton-cote { width: 100% !important; text-align: start !important; justify-content: flex-start !important;
  border-radius: 8px !important; padding: 10px 14px !important; font-size: .97rem !important; line-height: 1.6 !important;
  border: 1px solid #3A4050 !important; background: #20242E !important; color: var(--encre) !important; }
.sujet:hover, #cote .bouton-cote:hover { background: #292E3A !important; border-color: #56607A !important; }
#liste-conv { padding: 0 !important; }
#liste-conv .wrap { display: flex !important; flex-direction: column; gap: 6px; }
#liste-conv label { width: 100%; border-radius: 8px; padding: 9px 14px; background: #20242E; border: 1px solid #3A4050; cursor: pointer; }
#liste-conv label.selected { background: #172539; border-color: var(--bleu); }
#liste-conv label span { white-space: normal; text-align: start; line-height: 1.6; }
#liste-conv input { display: none; }
.hint { font-size: .85rem; color: var(--sourdine); margin: 4px 0 0; text-align: center; }

/* ---- en-tête ---- */
.tete { display: flex; align-items: center; gap: 16px; padding: 6px 2px 0; }
.tete .balance { width: 76px; height: 76px; flex: none; }
.tete h1 { font-family: 'Amiri', 'Traditional Arabic', serif; font-size: 2.9rem; line-height: 1.2; margin: 0; font-weight: 700; color: #fff; }
.tete .sous { color: #4C8DD6; font-size: 1.05rem; margin-top: 4px; }
.filet { height: 2px; background: var(--laiton); margin: 12px 0 16px; opacity: .9; }
.avis { background: var(--carte); border: 1px solid var(--trait); border-inline-start: 3px solid #4C8DD6; border-radius: 6px;
  padding: 12px 18px; margin-bottom: 22px; color: #C9D0DC; font-size: .98rem; line-height: 1.9; }

/* ---- accueil : exemples ---- */
.titre-bloc { font-weight: 700; font-size: 1.5rem; color: #fff; margin: 4px 0 12px; }
.exemples { display: grid !important; grid-template-columns: 1fr 1fr; gap: 12px !important; }
.exemples > * { min-width: 0 !important; }
.exemples button { width: 100% !important; text-align: start !important; justify-content: flex-start !important;
  padding: 13px 18px !important; border-radius: 8px !important; font-size: 1.02rem !important;
  background: var(--carte) !important; border: 1px solid #3A4050 !important; color: var(--encre) !important; }
.exemples button:hover { background: #222733 !important; border-color: #56607A !important; }

/* ---- bandeau vocal ---- */
.voix { border-radius: 10px; padding: 8px 14px; font-size: .95rem; display: flex; gap: 10px; align-items: flex-start; line-height: 1.7; }
.voix .puce { font-size: 1.15rem; }
.voix small { display: block; color: inherit; opacity: .8; }
.voix-haute { background: #12301F; border: 1px solid #25603F; color: #8FDDB4; }
.voix-moyenne { background: #2A2314; border: 1px solid #5A4720; color: #E9C779; }
.voix-faible, .voix-erreur { background: #35171A; border: 1px solid #6B2B30; color: #F0A4A8; }
.voix-info { background: #172539; border: 1px solid #2C4668; color: #A9CBF2; }

/* ---- fil de la conversation ---- */
.tour { margin-bottom: 26px; scroll-margin-top: 14px; }
.msg { display: flex; gap: 14px; align-items: flex-start; }
.msg .corps { flex: 1; min-width: 0; }
.msg-q { background: var(--carte); border-radius: 10px; padding: 14px 16px; align-items: center; }
.msg-q .corps { font-size: 1.1rem; line-height: 1.9; font-weight: 500; }
.msg-a { padding: 18px 4px 4px; }
.avatar { flex: none; width: 36px; height: 36px; border-radius: 9px; display: grid; place-items: center; }
.avatar svg { width: 100%; height: 100%; }
.avatar-u { background: #E5484D; } .avatar-u svg { width: 22px; height: 22px; }
.avatar-a { background: var(--carte2); border: 1px solid var(--trait); } .avatar-a svg { width: 26px; height: 26px; }
.badge-vocal { display: inline-block; background: #2A2314; color: #E9C779; border-radius: 6px; padding: 0 8px; font-size: .8rem; margin-inline-start: 8px; font-weight: 400; }
.corps p, .corps li { font-size: 1.12rem; line-height: 2.05; margin: 0 0 8px; color: #E1E6EF; }
.corps ul { margin: 4px 0 10px; padding-inline-start: 26px; }
.corps strong { color: #fff; }
.corps p.avert { font-style: italic; color: var(--sourdine); font-size: 1rem; margin-top: 10px; }
.erreur { background: #35171A; border: 1px solid #6B2B30; color: #F0A4A8; border-radius: 10px; padding: 12px 16px; line-height: 1.9; }
.erreur small { display: block; direction: ltr; text-align: left; opacity: .75; word-break: break-word; }

/* ---- attente ---- */
.statut { color: var(--sourdine); font-size: 1.05rem; padding: 6px 0; display: flex; align-items: center; gap: 12px; }
.pts { display: inline-flex; gap: 5px; }
.pts i { width: 8px; height: 8px; border-radius: 50%; background: var(--bleu); animation: saut 1.1s infinite ease-in-out; }
.pts i:nth-child(2) { animation-delay: .15s; } .pts i:nth-child(3) { animation-delay: .3s; }
@keyframes saut { 0%, 80%, 100% { transform: scale(.55); opacity: .45; } 40% { transform: scale(1); opacity: 1; } }

/* ---- ce que le bot a compris ---- */
.compris { margin: 10px 4px 0; font-size: .95rem; color: var(--sourdine); }
.compris summary { cursor: pointer; list-style: none; display: inline-block; padding: 2px 4px; }
.compris summary::-webkit-details-marker { display: none; }
.compris summary::before { content: "◂ "; }
.compris[open] summary::before { content: "▾ "; }
.compris .std { font-family: 'Amiri', serif; font-size: 1.2rem; color: var(--bleu); padding: 2px 4px; }
.mots { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px; }
.mots span { background: var(--carte); border: 1px solid #2C4668; color: var(--bleu); border-radius: 999px; padding: 1px 12px; font-size: .9rem; }

/* ---- sources (pastilles) ---- */
.sources { margin: 6px 4px 0 0; padding-top: 12px; border-top: 1px dashed var(--trait); display: flex; flex-direction: column; gap: 8px; }
.rang { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-start; }
.rang .lib { color: #C9D0DC; font-size: .95rem; padding-top: 3px; }
.src { border-radius: 14px; }
.src summary { cursor: pointer; list-style: none; width: fit-content; border: 1px solid #2B5C99; background: #10233B; color: #9CC4F5;
  border-radius: 999px; padding: 2px 16px; font-size: .95rem; font-family: 'Amiri', 'Tajawal', serif; }
.src summary::-webkit-details-marker { display: none; }
.src summary:focus-visible { outline: 3px solid var(--laiton); outline-offset: 2px; }
.src.autre summary { border-color: var(--trait); background: var(--carte); color: var(--sourdine); }
.src[open] { flex: 1 0 100%; }
.src-txt { margin-top: 8px; padding: 12px 18px; background: var(--carte); border: 1px solid var(--trait); border-radius: 10px;
  font-family: 'Amiri', serif; font-size: 1.15rem; line-height: 2.1; color: #D5DDE9; }

/* ---- barre de saisie (collée en bas) ---- */
#zone-saisie { position: sticky; bottom: 0; z-index: 30; gap: 8px !important; padding: 16px 0 8px !important;
  background: linear-gradient(to top, var(--fond) 78%, rgba(14,17,23,0)); }
#barre { background: var(--carte); border: 1px solid #3A4050 !important; border-radius: 12px; padding: 8px 10px !important;
  align-items: center; gap: 6px !important; flex-wrap: nowrap; }
#barre textarea, #barre input { background: transparent !important; border: 0 !important; box-shadow: none !important; }
#barre .block { padding: 0 !important; }
#saisie { flex: 1 1 auto !important; }
.colonne-icone { flex: 0 0 44px !important; min-width: 44px !important; width: 44px; padding: 0 !important; }
#envoi { min-width: 44px !important; width: 44px; height: 44px; border-radius: 10px !important; font-size: 1.35rem !important; padding: 0 !important;
  background: #2A2E39 !important; border: 0 !important; color: #AEB6C4 !important; }
#envoi:hover { background: var(--bleu-fort) !important; color: #fff !important; }

/* ---- icône du micro ---- */
.mic-wrap { position: relative; display: flex; align-items: center; justify-content: center; }
#mic-btn { width: 44px; height: 44px; border-radius: 10px; border: 0; background: transparent; color: #AEB6C4; cursor: pointer;
  display: grid; place-items: center; transition: background .15s, color .15s; padding: 0; position: relative; }
#mic-btn:hover { background: #2A2E39; color: #fff; }
#mic-btn:focus-visible { outline: 3px solid var(--laiton); outline-offset: 1px; }
#mic-btn svg { width: 23px; height: 23px; }
#mic-btn[data-etat="enregistrement"] { background: #C0262D; color: #fff; animation: rec 1.3s ease-in-out infinite; }
#mic-btn[data-etat="traitement"] { pointer-events: none; color: transparent; background: #2A2E39; }
#mic-btn[data-etat="traitement"]::after { content: ""; position: absolute; width: 20px; height: 20px; border-radius: 50%;
  border: 3px solid #56607A; border-top-color: var(--bleu); animation: tourne .8s linear infinite; }
.mic-hint { display: none; position: absolute; bottom: 56px; inset-inline-end: 0; white-space: nowrap; background: #262B36; color: #E6E8EE;
  border: 1px solid #3A4050; border-radius: 8px; padding: 5px 12px; font-size: .9rem; }
#mic-btn:not([data-etat="repos"]) ~ .mic-hint:not(:empty) { display: block; }
@keyframes rec { 0%,100% { box-shadow: 0 0 0 0 rgba(229,72,77,.5); } 50% { box-shadow: 0 0 0 8px rgba(229,72,77,0); } }
@keyframes tourne { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { #mic-btn, .pts i { animation: none !important; } }

@media (max-width: 900px) {
  #mise-en-page { flex-wrap: wrap !important; }
  #cote { flex: 1 0 100% !important; position: static; height: auto; order: 2; }
  #principal { padding: 14px 14px 0 !important; }
  .tete h1 { font-size: 2.2rem; } .tete .balance { width: 58px; height: 58px; }
  .exemples { grid-template-columns: 1fr; }
}

/* ================= Finitions « pro » ================= */

/* sens de lecture garanti */
.tour, .msg, .sources, .rang, .compris { direction: rtl; }
.msg { flex-direction: row; }

/* en-tête (balance + titre) collé à GAUCHE ; le texte arabe reste en RTL */
.tete { direction: ltr; justify-content: flex-start; }
.tete > div { direction: rtl; text-align: left; }

/* apparition douce de chaque échange */
.tour { animation: apparait .35s ease both; }
@keyframes apparait { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

/* avatars */
.avatar { width: 40px; height: 40px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,.35); }
.avatar-u { background: linear-gradient(145deg, #F0525A, #C0262D); }
.avatar-u svg { width: 24px; height: 24px; }
.avatar-a { background: linear-gradient(145deg, #232836, #1A1D26); border: 1px solid #343A48; }

/* carte de la question */
.msg-q { background: linear-gradient(180deg, #1B1F29, #171A22); border: 1px solid var(--trait);
  border-radius: 14px; padding: 14px 18px; box-shadow: 0 2px 10px rgba(0,0,0,.25); gap: 16px; }
.msg-q .corps { font-size: 1.12rem; font-weight: 600; color: #fff; }

/* carte de la réponse */
.msg-a { background: var(--carte); border: 1px solid var(--trait); border-radius: 14px;
  padding: 18px 20px; margin-top: 12px; gap: 16px; box-shadow: 0 2px 10px rgba(0,0,0,.2); }
.corps p, .corps li { font-size: 1.1rem; line-height: 2; }
.corps p.avert { border-top: 1px dashed var(--trait); padding-top: 10px; margin-top: 14px; }

/* « ce que j'ai compris » plus discret */
.compris { margin: 10px 6px 0; }
.compris summary { border-radius: 6px; transition: background .15s; }
.compris summary:hover { background: #1A1D26; color: #C9D0DC; }

/* sources : pastilles plus nettes */
.sources { margin: 12px 6px 0; }
.src summary { transition: background .15s, border-color .15s, transform .15s; }
.src summary:hover { background: #163152; border-color: #4C8DD6; transform: translateY(-1px); }
.src.autre summary:hover { background: #20242E; border-color: #56607A; }
.src-txt { border-inline-start: 3px solid var(--laiton); box-shadow: 0 2px 10px rgba(0,0,0,.2); }

/* barre de saisie */
#barre { box-shadow: 0 6px 24px rgba(0,0,0,.35); transition: border-color .15s, box-shadow .15s; }
#barre:focus-within { border-color: var(--bleu) !important; box-shadow: 0 0 0 3px rgba(111,168,232,.18), 0 6px 24px rgba(0,0,0,.35); }
#envoi { background: var(--bleu-fort) !important; color: #fff !important; }
#envoi:hover { background: #3A7CCB !important; }

/* cartes d'exemples */
.exemples button { transition: transform .15s, background .15s, border-color .15s, box-shadow .15s; }
.exemples button:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,.3); border-color: var(--bleu) !important; }

/* barre latérale */
#cote { border-inline-start: 1px solid var(--trait); }
#liste-conv label { transition: background .15s, border-color .15s; }
#liste-conv label:hover { background: #292E3A; }

/* en-tête */
.filet { background: linear-gradient(90deg, transparent, var(--laiton), transparent); height: 2px; }
.avis { border-radius: 10px; }

/* barres de défilement fines */
* { scrollbar-width: thin; scrollbar-color: #3A4050 transparent; }

@media (prefers-reduced-motion: reduce) { .tour { animation: none; } }
@media (max-width: 900px) { .msg-a, .msg-q { padding: 12px 12px; gap: 10px; } .avatar { width: 34px; height: 34px; } }

/* ---- zone de conversation avec sa propre barre de défilement ---- */
#principal { height: 100vh; max-height: 100vh; overflow: hidden !important; display: flex !important; flex-direction: column !important; }
#principal > * { flex-shrink: 0; }
#accueil { flex: 0 1 auto !important; min-height: 0 !important; overflow-y: auto !important; }
#fil { flex: 1 1 0 !important; min-height: 0 !important; overflow-y: auto !important; overflow-x: hidden !important;
  direction: ltr; padding: 4px 14px 8px 4px !important; gap: 0 !important; scroll-behavior: smooth; }
#fil::-webkit-scrollbar { width: 10px; }
#fil::-webkit-scrollbar-track { background: #12151C; border-radius: 8px; }
#fil::-webkit-scrollbar-thumb { background: #3A4358; border-radius: 8px; border: 2px solid #12151C; }
#fil::-webkit-scrollbar-thumb:hover { background: #56607A; }
#fil { scrollbar-width: auto; scrollbar-color: #3A4358 #12151C; }
#zone-saisie { flex: 0 0 auto !important; position: static; }
@media (max-width: 900px) {
  #principal { height: auto; max-height: none; overflow: visible !important; }
  #fil { max-height: 62vh; flex: 0 0 auto !important; }
}
"""

# ==============================================================================================
# 2. JavaScript (micro dans le navigateur, Entrée pour envoyer, défilement)
# ==============================================================================================
JS_FIN = "() => { if (window.__nawMicFin) { window.__nawMicFin(); } }"

JS_INIT = """
() => {
  if (window.__nawInit) { return; }
  window.__nawInit = true;

  /* ---- fait défiler vers le dernier échange quand il apparaît ---- */
  let dernier = "";
  new MutationObserver(() => {
    const el = document.querySelector('#courant .tour-courant');
    if (el && el.dataset.id !== dernier) {
      dernier = el.dataset.id;
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }).observe(document.body, { childList: true, subtree: true });

  /* ---- Entrée = envoyer, Shift+Entrée = nouvelle ligne ---- */
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Enter' || ev.shiftKey || ev.isComposing) { return; }
    const t = ev.target;
    if (!t || !t.closest || !t.closest('#saisie')) { return; }
    ev.preventDefault();
    const b = document.getElementById('envoi');
    if (b) { b.click(); }
  });

  /* ---- micro : un clic = on enregistre, un clic = on arrête ---- */
  let rec = null, flux = null, morceaux = [], minuteur = null, securite = null, debut = 0;
  const bouton = () => document.getElementById('mic-btn');
  const indice = () => document.querySelector('#mic-btn ~ .mic-hint');

  function etat(e, msg) {
    const b = bouton();
    if (!b) { return; }
    b.dataset.etat = e;
    b.setAttribute('aria-pressed', e === 'enregistrement' ? 'true' : 'false');
    const h = indice();
    if (h) { h.textContent = msg || ''; }
    clearTimeout(securite);
    if (e === 'traitement') { securite = setTimeout(() => etat('repos'), 90000); }
  }
  window.__nawMicFin = () => etat('repos');

  function ecrire(dv, pos, s) { for (let i = 0; i < s.length; i++) { dv.setUint8(pos + i, s.charCodeAt(i)); } }

  /* décode l'enregistrement du navigateur et le convertit en WAV 16 kHz mono (lu partout, sans ffmpeg) */
  async function versWav(blob) {
    const buf = await blob.arrayBuffer();
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const audio = await ctx.decodeAudioData(buf);
    ctx.close();
    const cible = 16000;
    const n = Math.max(1, Math.ceil(audio.duration * cible));
    const off = new OfflineAudioContext(1, n, cible);
    const src = off.createBufferSource();
    src.buffer = audio;
    src.connect(off.destination);
    src.start();
    const pcm = (await off.startRendering()).getChannelData(0);
    const dv = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    ecrire(dv, 0, 'RIFF'); dv.setUint32(4, 36 + pcm.length * 2, true); ecrire(dv, 8, 'WAVE');
    ecrire(dv, 12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, cible, true); dv.setUint32(28, cible * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    ecrire(dv, 36, 'data'); dv.setUint32(40, pcm.length * 2, true);
    for (let i = 0; i < pcm.length; i++) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      dv.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    const octets = new Uint8Array(dv.buffer);
    let bin = '';
    for (let i = 0; i < octets.length; i += 0x8000) { bin += String.fromCharCode.apply(null, octets.subarray(i, i + 0x8000)); }
    return btoa(bin);
  }

  function envoyer(b64) {
    const champ = document.querySelector('#audio-b64 textarea') || document.querySelector('#audio-b64 input');
    if (!champ) { etat('repos'); return; }
    champ.value = 'data:audio/wav;base64,' + b64;
    champ.dispatchEvent(new Event('input', { bubbles: true }));
  }

  async function demarrer() {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      alert('المتصفح متاعك ما يدعمش التسجيل الصوتي. جرّب Chrome ولا Edge.');
      return;
    }
    try {
      flux = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      alert('ما نجمتش نستعمل الميكرو. اسمح للمتصفح باستعمال الميكرو وعاود.');
      return;
    }
    morceaux = [];
    rec = new MediaRecorder(flux);
    rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) { morceaux.push(ev.data); } };
    rec.onstop = async () => {
      clearTimeout(minuteur);
      flux.getTracks().forEach((t) => t.stop());
      const duree = (Date.now() - debut) / 1000;
      if (duree < 0.5 || !morceaux.length) { etat('repos'); return; }
      etat('traitement', 'نسمع في الصوت...');
      try {
        envoyer(await versWav(new Blob(morceaux, { type: rec.mimeType })));
      } catch (e) {
        console.error(e);
        etat('repos');
        alert('ما نجمتش نقرا التسجيل. عاود.');
      }
    };
    rec.start();
    debut = Date.now();
    etat('enregistrement', 'نسجّل... اضغط كي تكمّل');
    minuteur = setTimeout(arreter, 60000);
  }

  function arreter() { if (rec && rec.state !== 'inactive') { rec.stop(); } }

  document.addEventListener('click', (ev) => {
    const b = ev.target.closest && ev.target.closest('#mic-btn');
    if (!b) { return; }
    ev.preventDefault();
    const e = b.dataset.etat || 'repos';
    if (e === 'enregistrement') { arreter(); } else if (e === 'repos') { demarrer(); }
  });
}
"""


# ==============================================================================================
# 3. Petits blocs HTML
# ==============================================================================================
def _etoile(cx, cy, grand, petit) -> str:
    """Points d'une étoile à 5 branches."""
    pts = []
    for i in range(10):
        a = math.radians(-90 + 36 * i)
        r = grand if i % 2 == 0 else petit
        pts.append(f"{cx + r * math.cos(a):.2f},{cy + r * math.sin(a):.2f}")
    return " ".join(pts)


# Emblème du drapeau tunisien : disque BLANC, croissant et étoile ROUGES (#E70013). viewBox 0 0 40 40.
_DISQUE = ('<circle cx="20" cy="20" r="19" fill="#FFFFFF"/>'
           '<circle cx="19.5" cy="20" r="12" fill="#E70013"/>'
           '<circle cx="22.6" cy="20" r="9.6" fill="#FFFFFF"/>'
           f'<polygon points="{_etoile(22.4, 20, 5.4, 2.2)}" fill="#E70013"/>')


def _balance(classe="balance") -> str:
    """La balance de la justice, en laiton, surmontée de l'emblème tunisien."""
    return f"""<svg class="{classe}" viewBox="0 0 120 120" aria-hidden="true">
  <g fill="none" stroke="#E4B95A" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round">
    <path d="M60 33v73"/><path d="M34 106h52"/><path d="M22 44h76"/>
    <path d="M22 44 12 76M22 44l10 32"/><path d="M98 44 88 76M98 44l10 32"/>
    <path d="M6 76h36c0 11-8 17-18 17S6 87 6 76z"/><path d="M78 76h36c0 11-8 17-18 17S78 87 78 76z"/>
  </g>
  <g transform="translate(60 20) scale(.72) translate(-20 -20)">{_DISQUE}</g>
</svg>"""


_PERSONNE = ('<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.9" stroke-linecap="round" aria-hidden="true">'
             '<circle cx="12" cy="8.5" r="3.8"/><path d="M4.5 20.5c0-4.1 3.4-7 7.5-7s7.5 2.9 7.5 7"/></svg>')
AVATAR_Q = f'<span class="avatar avatar-u">{_PERSONNE}</span>'
AVATAR_R = f'<span class="avatar avatar-a">{_balance("")}</span>'

HERO = f"""
<div class="tete">
  {_balance("balance")}
  <div>
    <h1>نوّرني</h1>
    <div class="sous">مساعد معلومات مجلة الأحوال الشخصية التونسية · أمر 13 أوت 1956</div>
  </div>
</div>
<div class="filet"></div>
<div class="avis">هاذي معلومات عامة على مجلة الأحوال الشخصية، موش استشارة قانونية. للحصول على استشارة قانونية على حالتك، شوف محامي مرخّص ولا المحكمة.</div>
"""

# الميكرو : أيقونة فقط
MIC_HTML = """
<div class="mic-wrap">
  <button type="button" id="mic-btn" data-etat="repos" aria-label="احكي بالميكرو" title="احكي بالميكرو">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0"/><path d="M12 18v3"/><path d="M9 21h6"/>
    </svg>
  </button>
  <span class="mic-hint" role="status"></span>
</div>
"""

# أسئلة تظهر في بداية المحادثة
EXEMPLES = [
    "شنية شروط الزواج؟",
    "كيفاش يصير الطلاق؟",
    "قدّاش النفقة بعد الطلاق؟",
    "شكون يخذ الحضانة بعد الطلاق؟",
    "كيفاش يتقسم الميراث؟",
    "شنوّة المهر وكيفاش يتحدد؟",
]
# مواضيع أخرى في العمود الجانبي
SUJETS = [
    "شنوّة أحكام الهبة؟",
    "نجم نوصي بفلوسي لغير ولادي؟",
    "شنوّة العدّة بعد الطلاق ولا الوفاة؟",
    "شكون يتولّى الولاية في الزواج؟",
]

_ARABE_INDIEN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_AVERT = re.compile(r"استشار|consultation|avocat|محامي|mouhemi|conseil juridique", re.I)


def _esc(t) -> str:
    return html.escape(str(t if t is not None else ""), quote=True)


def _md_blocs(texte: str) -> list:
    """Mini-Markdown sûr (gras, listes, paragraphes) -> liste de blocs HTML. dir=auto : l'arabizi reste de gauche à droite."""
    sortie, liste = [], []

    def fermer():
        if liste:
            sortie.append("<ul dir='auto'>" + "".join(f"<li>{x}</li>" for x in liste) + "</ul>")
            liste.clear()

    def inline(t):
        t = _esc(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        return t.replace("*", "").replace("`", "")

    for ligne in (texte or "").replace("\r", "").split("\n"):
        s = ligne.strip()
        if not s:
            fermer()
            continue
        s = re.sub(r"^#{1,6}\s*", "", s)
        m = re.match(r"^(?:[-•*]|\d+[.)])\s+(.*)$", s)
        if m:
            liste.append(inline(m.group(1)))
        else:
            fermer()
            sortie.append(f"<p dir='auto'>{inline(s)}</p>")
    fermer()
    return sortie


def _md_reponse(texte: str) -> str:
    """Comme _md, mais le dernier paragraphe (l'avertissement « ce n'est pas une consultation ») est mis en italique."""
    blocs = _md_blocs(texte)
    if blocs and blocs[-1].startswith("<p") and len(blocs[-1]) < 500 and _AVERT.search(blocs[-1]):
        blocs[-1] = blocs[-1].replace("<p dir='auto'>", "<p dir='auto' class='avert'>", 1)
    return "".join(blocs)


def _msg_q(question: str, vocal: bool = False) -> str:
    # dir="rtl" : l'avatar (premier élément) se place à DROITE de la question
    badge = '<span class="badge-vocal">🎙️ من الصوت</span>' if vocal else ""
    return (f'<div class="msg msg-q" dir="rtl">{AVATAR_Q}'
            f'<div class="corps" dir="auto">{_esc(question)}{badge}</div></div>')


def _msg_r(corps: str) -> str:
    return f'<div class="msg msg-a" dir="rtl">{AVATAR_R}<div class="corps">{corps}</div></div>'


def _statut(msg: str) -> str:
    return _msg_r(f'<div class="statut"><span class="pts"><i></i><i></i><i></i></span><span>{_esc(msg)}</span></div>')


def _erreur(msg: str, detail: str = "") -> str:
    d = f"<small>{_esc(detail[:220])}</small>" if detail else ""
    return f'<div class="erreur">⚠️ {_esc(msg)}{d}</div>'


def _html_compris(n: dict, question: str) -> str:
    """Ce que le bot a compris : replié par défaut, pour ne pas encombrer."""
    mots = "".join(f"<span>{_esc(m)}</span>" for m in (n.get("mots_cles") or []))
    mots = f'<div class="mots">{mots}</div>' if mots else ""
    suite = " · 💬 كمّلت على الموضوع" if n.get("suite") else ""
    return (f'<details class="compris"><summary>هكا فهمت سؤالك{suite}</summary>'
            f'<div class="std">{_esc(n.get("arabe_standard", question))}</div>{mots}</details>')


def _est_cite(reponse: str, numero) -> bool:
    """Vrai si la réponse cite cet article (ex : « (الفصل 5) », « 5 الفصل », « fasl 5 »)."""
    m = re.match(r"\d+", str(numero))
    if not m:
        return False
    n = m.group(0)
    txt = (reponse or "").translate(_ARABE_INDIEN)
    mot = r"(?:الفصل|فصل|الفصول|article|art\.?|fasl|fasel|fsl|5asl|el\s*5asl|el\s*fasl)"
    return bool(
        re.search(rf"{mot}\s*[(\[:]?\s*{n}(?!\d)", txt, re.I)
        or re.search(rf"(?<!\d){n}\s*[)\]]?\s*{mot}", txt, re.I)
    )


def _pastille(a: dict, autre: bool) -> str:
    num, texte = a.get("numero", "?"), (a.get("texte") or "").strip()
    cls = "src autre" if autre else "src"
    return (f'<details class="{cls}"><summary>الفصل {_esc(num)}</summary>'
            f'<div class="src-txt" dir="auto">{_esc(texte)}</div></details>')


def _html_sources(articles: list, reponse: str = "") -> str:
    """Pastilles « المصدر: الفصل 46 » : on clique pour lire le texte de loi. Les articles cités d'abord."""
    if not articles:
        return ""
    cites = [a for a in articles if _est_cite(reponse, a.get("numero", "?"))]
    autres = [a for a in articles if not any(a is c for c in cites)]
    rangs = []
    if cites:
        rangs.append('<div class="rang"><span class="lib">المصدر:</span>' + "".join(_pastille(a, False) for a in cites) + "</div>")
        if autres:
            rangs.append('<div class="rang"><span class="lib">فصول أخرى لقيتها:</span>' + "".join(_pastille(a, True) for a in autres) + "</div>")
    else:
        rangs.append('<div class="rang"><span class="lib">الفصول اللي لقيتها:</span>' + "".join(_pastille(a, True) for a in articles) + "</div>")
    return '<div class="sources">' + "".join(rangs) + "</div>"


def _html_tour(question, vocal, n, corps, sources="", tid=None) -> str:
    """Un échange complet. Avec `tid` = échange en cours (le navigateur défile jusqu'à lui)."""
    attr = f' tour-courant" data-id="{_esc(tid)}' if tid else ""
    return (f'<div class="tour{attr}">{_msg_q(question, vocal)}'
            f'{_html_compris(n, question) if n else ""}{corps}{sources}</div>')


def _vue_simple(t) -> str:
    """Vue de secours d'un tour ancien (sans HTML sauvegardé) : question + réponse."""
    if not isinstance(t, dict):
        return ""
    return _html_tour(t.get("q", ""), False, None, _msg_r(_md_reponse(t.get("r", ""))))


def _html_voix(res) -> str:
    """Bandeau d'état après transcription du vocal."""
    t = f"{res.temps_calcul:.1f}"
    if res.code == "trop_court":
        return '<div class="voix voix-faible"><span class="puce">🎙️</span><span>التسجيل قصير برشا. اضغط وكمّل الجملة.</span></div>'
    if res.code == "vide":
        return '<div class="voix voix-faible"><span class="puce">🔇</span><span>التسجيل فارغ. قرّب من الميكرو وعاود.</span></div>'
    if res.code == "pas_de_parole":
        return '<div class="voix voix-faible"><span class="puce">🔇</span><span>ما سمعتش كلام في التسجيل. عاود احكي بصوت أعلى شوية.</span></div>'
    if res.niveau == "haute":
        cls, ico, msg = "voix-haute", "✅", "سمعتك مليح. النص تحت، تنجم تبعثو كيما هو."
    elif res.niveau == "moyenne":
        cls, ico, msg = "voix-moyenne", "👂", "سمعتك، أما شوف النص مرة قبل ما تبعث."
    else:
        cls, ico, msg = "voix-faible", "⚠️", "ما سمعتش مليح. صلّح الكلمات الغالطة في النص وبعدها ابعث."
    extra = "قصّينا التسجيل لأنو طويل برشا. " if res.code == "tronque" else ""
    conf = f"الثقة: {res.confiance:.0%} · " if res.confiance is not None else ""
    return (f'<div class="voix {cls}"><span class="puce">{ico}</span><span>{msg}'
            f'<small>{extra}{conf}{t} ثانية</small></span></div>')


# ==============================================================================================
# 4. Conversations (gardées dans le navigateur de l'utilisateur)
# ==============================================================================================
def _json_safe(x):
    """Copie sérialisable en JSON (pour le stockage dans le navigateur)."""
    return json.loads(json.dumps(x, ensure_ascii=False, default=str))


def _choix(convs):
    return [(c.get("titre") or "محادثة", c["id"]) for c in (convs or [])]


def _sauver(convs, conv_id, memoire, vues):
    """Enregistre la conversation courante (la crée au premier échange). Retourne (convs, id)."""
    convs = list(convs or [])
    cur = next((c for c in convs if c.get("id") == conv_id), None)
    if cur is None:
        q = ""
        if memoire and isinstance(memoire[0], dict):
            q = str(memoire[0].get("q", ""))
        cur = {"id": f"c{int(time.time() * 1000)}", "titre": " ".join(q.split())[:42] or "محادثة"}
    else:
        convs.remove(cur)
    cur["memoire"] = _json_safe(memoire)       # pour que le modèle se souvienne
    cur["vues"] = [str(v) for v in vues]       # pour réafficher la conversation telle quelle
    convs.insert(0, cur)                       # la dernière conversation active en haut
    return convs[:30], cur["id"]


def _maj_liste(convs, conv_id):
    return gr.update(choices=_choix(convs), value=conv_id)


# ==============================================================================================
# 5. Logique
# ==============================================================================================
_MSG_CHARGEMENT = ('<div class="voix voix-info"><span class="puce">⏳</span><span>موديل الصوت مازال يتحمّل (أول مرة ياخو وقت حسب الإنترنت). '
                   'تنجم تكتب سؤالك توّا، ولا تعاود الصوت كي يخلص.<small>شوف الـterminal: السطر [stt] يقلك وين وصل.</small></span></div>')


def ecouter(audio, langue, auto_envoi):
    """Transcription d'un fichier audio -> zone de texte. Retourne (texte, bandeau, vocal, envoyer ?)."""
    if not audio:
        return gr.update(), "", False, False
    if _etat_stt() == "chargement":
        return gr.update(), _MSG_CHARGEMENT, False, False
    try:
        res = _transcrire_detail(audio, langue)
    except Exception as e:  # noqa: BLE001
        print(f"[app] erreur vocal : {e}", flush=True)
        msg = ('<div class="voix voix-erreur"><span class="puce">⚠️</span><span>موديل الصوت ما خدمش. اكتب سؤالك بدل الصوت وعاود بعد شوية.'
               f'<small dir="ltr">{_esc(str(e)[:200])}</small></span></div>')
        return gr.update(), msg, False, False
    if not res.texte:
        return gr.update(), _html_voix(res), False, False
    envoyer = bool(auto_envoi) and res.niveau in ("haute", "moyenne")
    return res.texte, _html_voix(res), True, envoyer


def ecouter_b64(donnee, langue, auto_envoi):
    """Le micro du navigateur envoie un WAV encodé en base64 : on le met dans un fichier temporaire puis on le transcrit."""
    if not donnee or len(donnee) < 200:
        return gr.update(), gr.update(), gr.update(), gr.update()
    try:
        brut = base64.b64decode(donnee.split(",", 1)[-1])
    except Exception as e:  # noqa: BLE001
        print(f"[app] audio illisible : {e}", flush=True)
        msg = '<div class="voix voix-erreur"><span class="puce">⚠️</span><span>التسجيل ما وصلش مليح. عاود.</span></div>'
        return gr.update(), msg, False, False
    fd, chemin = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with open(chemin, "wb") as f:
            f.write(brut)
        return ecouter(chemin, langue, auto_envoi)
    finally:
        try:
            os.remove(chemin)
        except OSError:
            pass


def _poser_core(texte, vocal, k, memoire, sortie):
    """Pipeline complet : comprendre -> chercher -> répondre. Chaque étape renvoie le HTML de l'échange en cours."""
    question = (texte or "").strip()
    if not question:
        yield _erreur("اكتب سؤالك ولا احكي بالميكرو قبل ما تبعث.")
        return
    k = int(k or 5)
    vocal = bool(vocal)
    tid = sortie.get("tid", "0")
    sortie["demarre"] = True          # une vraie question est lancée : on cache l'écran d'accueil

    # 1. comprendre
    yield _html_tour(question, vocal, None, _statut("نفهم في سؤالك..."), tid=tid)
    try:
        n = normalize(question, vocal, memoire)
    except Exception as e:  # noqa: BLE001
        yield _html_tour(question, vocal, None,
                         _erreur("ما نجمتش نفهم السؤال. الخدمة متاع الذكاء الاصطناعي مشغولة ولا فما مشكل في الكلاو. عاود بعد شوية.", str(e)), tid=tid)
        return

    # 2. chercher dans la Majalla
    yield _html_tour(question, vocal, n, _statut("نقلّب في فصول المجلة..."), tid=tid)
    try:
        articles = mem.fusionner_articles(search(requete_de(n), k), n, memoire, k)
    except Exception as e:  # noqa: BLE001
        yield _html_tour(question, vocal, n,
                         _erreur("صار مشكل وقت التقليب في الفصول. تأكد إلي عملت python build_index.py.", str(e)), tid=tid)
        return

    # 3. répondre (mêmes instructions et même contexte que rag.repondre)
    yield _html_tour(question, vocal, n, _statut("نكتب الجواب..."), tid=tid)
    prompt = construire_prompt(question, articles, memoire, n.get("ecriture"))
    try:
        reponse = llm(SYSTEM, prompt, max_tokens=3500, modele=MODELE_REPONSE)
        reponse = reponse.rstrip() + "\n\n" + avertissement(n.get("ecriture"))
    except Exception as e:  # noqa: BLE001
        yield _html_tour(question, vocal, n,
                         _erreur("ما نجمتش نكتب الجواب توّا (الخدمة مشغولة ولا فما مشكل في الكلاو). الفصول اللي لقيتها تحت، تنجم تقراها وعاود بعد شوية.", str(e)),
                         _html_sources(articles), tid=tid)
        return
    sortie["tour"] = mem.nouveau_tour(question, n, reponse, articles)   # on garde cet échange en mémoire
    corps, sources = _msg_r(_md_reponse(reponse)), _html_sources(articles, reponse)
    sortie["vue"] = _html_tour(question, vocal, n, corps, sources)       # version à ranger dans le fil
    yield _html_tour(question, vocal, n, corps, sources, tid=tid)


def poser(texte, vocal, k, memoire=None, vues=None, convs=None, conv_id=None):
    """Pipeline avec mémoire et conversations.

    Sorties : échange en cours, mémoire, vues, fil (échanges précédents), zone de texte, accueil,
    conversations, id, liste, bandeau vocal.
    """
    memoire, vues, convs = list(memoire or []), list(vues or []), list(convs or [])
    avant = "".join(vues)
    sortie, etat = {"tid": str(time.time_ns())}, None
    for etat in _poser_core(texte, vocal, k, memoire, sortie):
        lance = bool(sortie.get("demarre"))
        yield (etat, memoire, vues, avant, gr.update(), gr.update(visible=False) if lance else gr.update(),
               convs, conv_id, gr.update(), "" if lance else gr.update())
    if etat is not None and "tour" in sortie:
        memoire = mem.ajouter(memoire, sortie["tour"])
        vues = vues + [sortie["vue"]]
        convs, conv_id = _sauver(convs, conv_id, memoire, vues)
        # on vide la zone de texte, prête pour la question suivante
        yield (etat, memoire, vues, avant, "", gr.update(visible=False), convs, conv_id, _maj_liste(convs, conv_id), "")


def envoi_auto(texte, vocal, envoyer, k, memoire, vues, convs, conv_id):
    """Après un vocal bien compris : on envoie tout de suite si l'option est activée."""
    if not envoyer:
        yield tuple(gr.update() for _ in range(10))
        return
    yield from poser(texte, vocal, k, memoire, vues, convs, conv_id)


def charger(cid, convs):
    """Ouvre une conversation de la liste. Sorties : en cours, mémoire, vues, fil, texte, accueil, id, bandeau vocal."""
    for c in convs or []:
        if c.get("id") == cid:
            m = list(c.get("memoire") or [])
            v = list(c.get("vues") or [])
            if len(v) != len(m):                       # ancienne sauvegarde sans HTML : on reconstruit
                v = [_vue_simple(t) for t in m]
            return "", m, v, "".join(v), "", gr.update(visible=not m), cid, ""
    return tuple(gr.update() for _ in range(8))


def restaurer(convs):
    """Au chargement de la page : on remet la liste des conversations gardées dans le navigateur."""
    return gr.update(choices=_choix(convs), value=None)


def _reset():
    """Page vierge. Sorties : texte, bandeau vocal, vocal, envoyer, en cours, mémoire, vues, fil, accueil, id."""
    return ("", "", False, False, "", [], [], "", gr.update(visible=True), None)


def nouvelle():
    """Nouvelle conversation : on repart de zéro, mais les anciennes restent dans la liste."""
    return (*_reset(), gr.update(value=None))


def tout_effacer():
    """On supprime aussi toutes les conversations gardées."""
    return (*_reset(), [], gr.update(choices=[], value=None))


# ==============================================================================================
# 6. Interface
# ==============================================================================================
def _kw(cls, **kwargs):
    """Garde seulement les arguments connus par la version de Gradio installée (5 ou 6)."""
    ok = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kwargs.items() if k in ok}


THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate")
_style = {"theme": THEME, "css": CSS}
if "css" in inspect.signature(gr.Blocks.__init__).parameters:     # Gradio 5 : le style se donne à Blocks
    demo = gr.Blocks(title="نوّرني · مجلة الأحوال الشخصية", **_style)
    LAUNCH_KW = {}
else:                                                              # Gradio 6 : le style se donne à launch()
    demo = gr.Blocks(title="نوّرني · مجلة الأحوال الشخصية")
    LAUNCH_KW = _style


def _html(contenu, **kw):
    return gr.HTML(contenu, **_kw(gr.HTML, elem_classes="nu", container=False, padding=False, **kw))


with demo:
    vocal_etat = gr.State(False)      # la question vient-elle d'un vocal ?
    envoyer_etat = gr.State(False)    # faut-il envoyer automatiquement après la transcription ?
    memoire_etat = gr.State([])       # mémoire de la conversation courante (pour le modèle)
    vues_etat = gr.State([])          # HTML des échanges terminés (pour l'affichage)
    conv_id = gr.State(None)          # identifiant de la conversation courante
    try:                              # liste des conversations : gardée dans le navigateur si Gradio sait le faire
        convs_etat = gr.BrowserState([], storage_key="nawwarni_conversations")
    except Exception:  # noqa: BLE001
        convs_etat = gr.State([])
    # canal caché : le micro du navigateur y dépose le son (WAV en base64)
    audio_b64 = gr.Textbox(**_kw(gr.Textbox, elem_id="audio-b64", elem_classes="cache", container=False,
                                 lines=1, max_lines=1, show_label=False, label="audio"))

    with gr.Row(equal_height=False, elem_id="mise-en-page"):
        # ---- zone principale (à droite en lecture arabe) ----
        with gr.Column(scale=1, elem_id="principal"):
            _html(HERO)

            # écran d'accueil : exemples de questions (disparaît dès le premier échange)
            with gr.Column(visible=True, elem_id="accueil") as accueil:
                _html('<div class="titre-bloc">ابدا بسؤال</div>')
                with gr.Row(elem_classes="exemples"):
                    boutons_exemples = [gr.Button(q, variant="secondary") for q in EXEMPLES]

            # fil de la conversation : zone avec barre de défilement (monter / descendre)
            with gr.Column(elem_id="fil"):
                histo_html = _html("", elem_id="histo")        # les échanges précédents
                courant_html = _html("", elem_id="courant")    # l'échange en cours

            # barre de saisie : texte + icône du micro + envoi, collée en bas
            with gr.Column(elem_id="zone-saisie"):
                voix_html = _html("")
                with gr.Row(elem_id="barre"):
                    txt = gr.Textbox(
                        **_kw(gr.Textbox, label="سؤالك", show_label=False, container=False, lines=1, max_lines=4,
                              elem_id="saisie", autofocus=True,
                              placeholder="اكتب سؤالك على مجلة الأحوال الشخصية...   ·   9addeh el nafa9a ba3d el tla9 ?"))
                    with gr.Column(scale=0, min_width=44, elem_classes="colonne-icone"):
                        _html(MIC_HTML)
                    with gr.Column(scale=0, min_width=44, elem_classes="colonne-icone"):
                        bouton = gr.Button("↑", variant="secondary", elem_id="envoi")
                _html('<div class="hint">اضغط على الميكرو باش تحكي وضغطة أخرى كي تكمّل. الذاكرة مفعّلة: تنجم تكمّل بسؤال على نفس الموضوع (مثلا: «و كان عندي 3 ولاد؟»).</div>')

        # ---- colonne de gauche : à propos, conversations, sujets ----
        with gr.Column(scale=0, min_width=280, elem_id="cote"):
            _html('<div class="titre-cote">عن المساعد</div>'
                  '<div class="apropos">يقلّب في فصول مجلة الأحوال الشخصية التونسية ويجاوب بالتونسي، '
                  'بالاستناد للفصول اللي لقاهم برك، مع ذكر أرقام الفصول.</div>')
            vider = gr.Button("＋ محادثة جديدة", elem_classes="bouton-cote")
            _html('<div class="titre-cote">المحادثات</div>')
            liste = gr.Radio(**_kw(gr.Radio, choices=[], value=None, show_label=False, label="المحادثات",
                                   container=False, elem_id="liste-conv", interactive=True))
            _html('<div class="titre-cote" style="margin-top:8px">مواضيع أخرى للاستكشاف</div>')
            boutons_sujets = [gr.Button(q, size="sm", variant="secondary", elem_classes="sujet") for q in SUJETS]
            with gr.Accordion("إعدادات", open=False):
                langue = gr.Radio(
                    **_kw(gr.Radio, label="لغة الصوت",
                          choices=[("تونسي بالعربية", "ar"), ("تونسي + كلمات فرنسية", "ar-fr")], value="ar-fr"))
                auto_envoi = gr.Checkbox(**_kw(gr.Checkbox, label="ابعث السؤال وحدو بعد ما نحكي (كان الصوت واضح)", value=True))
                k = gr.Slider(**_kw(gr.Slider, label="عدد الفصول اللي نقلّب عليهم", minimum=3, maximum=8, step=1, value=5))
            effacer_tout = gr.Button("🗑 مسح كل المحادثات", size="sm", elem_classes="bouton-cote")

    # ---- branchements ----
    sorties_m = [courant_html, memoire_etat, vues_etat, histo_html, txt, accueil, convs_etat, conv_id, liste, voix_html]
    entrees = [txt, vocal_etat, k, memoire_etat, vues_etat, convs_etat, conv_id]
    pas_de_progres = {"show_progress": "hidden"}

    # envoi par le bouton ↑ ou par Entrée
    bouton.click(poser, entrees, sorties_m, **pas_de_progres)
    txt.submit(poser, entrees, sorties_m, **pas_de_progres)
    # si l'utilisateur corrige le texte à la main, ce n'est plus « du vocal brut »
    txt.input(lambda: False, None, vocal_etat, show_progress="hidden")

    # vocal : le micro dépose le son, on transcrit dans la zone de saisie, puis envoi si l'option est cochée
    audio_b64.change(ecouter_b64, [audio_b64, langue, auto_envoi], [txt, voix_html, vocal_etat, envoyer_etat],
                     show_progress="hidden").then(
        None, None, None, js=JS_FIN).then(
        envoi_auto, [txt, vocal_etat, envoyer_etat, k, memoire_etat, vues_etat, convs_etat, conv_id], sorties_m, **pas_de_progres)

    # exemples de questions et sujets : un clic = la question part
    def _fixer(q):
        def _f():
            return q, False
        return _f

    for b, q in zip(boutons_exemples + boutons_sujets, EXEMPLES + SUJETS):
        b.click(_fixer(q), None, [txt, vocal_etat], show_progress="hidden").then(
            poser, entrees, sorties_m, **pas_de_progres)

    # conversations
    reset_sorties = [txt, voix_html, vocal_etat, envoyer_etat, courant_html, memoire_etat, vues_etat, histo_html, accueil, conv_id]
    vider.click(nouvelle, None, reset_sorties + [liste], show_progress="hidden")
    effacer_tout.click(tout_effacer, None, reset_sorties + [convs_etat, liste], show_progress="hidden")
    liste.input(charger, [liste, convs_etat],
                [courant_html, memoire_etat, vues_etat, histo_html, txt, accueil, conv_id, voix_html],
                show_progress="hidden")
    demo.load(restaurer, [convs_etat], [liste], show_progress="hidden")
    demo.load(None, None, None, js=JS_INIT)      # micro, Entrée pour envoyer, défilement


if __name__ == "__main__":
    if hasattr(stt, "precharger"):
        stt.precharger()      # le modèle Whisper se charge en arrière-plan pendant que la page s'ouvre
    demo.queue().launch(**LAUNCH_KW)