"""Application Streamlit du projet Deep Learning : sentiment des tweets, auto-complétion en français et en wolof.

Lancer en local : streamlit run app.py
Le dossier models/ contient, pour chaque page, un modèle (.keras) et ses informations (.json).
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from autocomplete_utils import Autocompleteur, ajouter_mot, nettoyer
from sentiment_utils import clean_text

MODELS = Path(__file__).parent / "models"
NOMS = {"SimpleRNN": "SimpleRNN", "BiSimpleRNN": "SimpleRNN bidirectionnel", "LSTM": "LSTM",
        "BiLSTM": "LSTM bidirectionnel", "GRU": "GRU", "BiGRU": "GRU bidirectionnel"}
EXEMPLES = {"fr": ["le président de la", "il est important de", "les élèves de l'"],
            "wol": ["njiitu réew mi", "xale yi dañu", "nit ñi ci"]}

st.set_page_config(page_title="RNN, LSTM et GRU sur du texte", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger(nom):
    """Lit un modèle et ses informations, une seule fois. Renvoie None s'il manque un fichier."""
    f_modele, f_infos = MODELS / f"{nom}.keras", MODELS / f"{nom}.json"
    if not (f_modele.exists() and f_infos.exists()):
        return None
    import keras
    return keras.models.load_model(f_modele), json.loads(f_infos.read_text(encoding="utf-8"))


def ou_message(nom):
    charge = charger(nom)
    if charge is None:
        st.info(f"Ce modèle n'est pas encore installé : ajoutez `{nom}.keras` et `{nom}.json` dans le dossier `models/`.")
        st.stop()
    return charge


def page_sentiment():
    st.title("Sentiment d'un tweet")
    modele, infos = ou_message("sentiment")
    st.write(f"Le modèle **{NOMS[infos['best_model']]}** dit si un tweet en français est positif ou négatif.")
    with st.form("tweet"):
        tweet = st.text_area("Votre tweet", placeholder="Je suis trop content, quelle belle journée !")
        envoye = st.form_submit_button("Analyser", type="primary")
    if envoye:
        texte = clean_text(tweet)
        if not texte:
            st.warning("Écrivez au moins un mot.")
        else:
            import tensorflow as tf
            p = float(modele(tf.constant([[texte]]), training=False)[0][0])
            if p >= 0.5:
                st.success(f"**Positif**, à {p:.0%}")
            else:
                st.error(f"**Négatif**, à {1 - p:.0%}")
            st.caption(f"Texte lu par le modèle après nettoyage : {texte}")
    with st.expander("Comparaison des 6 modèles"):
        t = pd.DataFrame(infos["results"])
        t["model"] = t["model"].map(NOMS)
        t = t.set_index("model")[["val_accuracy", "accuracy", "f1"]]
        t.index.name = "Modèle"
        t.columns = ["Accuracy validation", "Accuracy test", "F1 test"]
        st.dataframe(t.style.format("{:.1%}"))
        st.caption("Le meilleur modèle est choisi sur la validation. Le test donne le score final.")


def page_completion(langue, titre):
    st.title(titre)
    modele, infos = ou_message(f"autocomplete_{langue}")
    ac = Autocompleteur(modele, infos["word_index"], infos["max_len"])
    cle = f"texte_{langue}"
    st.session_state.setdefault(cle, EXEMPLES[langue][0])

    def ecrire(valeur):
        st.session_state[cle] = valeur

    st.write(f"Le modèle **{NOMS[infos['meilleur']]}** propose la suite de votre phrase.")
    st.caption("Exemples")
    for col, ex in zip(st.columns(3), EXEMPLES[langue]):
        col.button(ex, key=f"ex_{langue}_{ex}", on_click=ecrire, args=(ex,), width="stretch")

    st.text_area("Début de la phrase (Ctrl + Entrée pour valider)", key=cle, height=100)
    texte = st.session_state[cle]
    mots = nettoyer(texte).split()
    if not mots:
        st.warning("Écrivez au moins un mot.")
        st.stop()
    inconnus = [m for m in mots if m not in ac.word_index]
    if inconnus:
        st.caption("Mots que le modèle ne connaît pas : " + ", ".join(dict.fromkeys(inconnus)))

    st.subheader("Mot suivant")
    st.caption("Cliquez sur un mot pour l'ajouter.")
    for col, (mot, p) in zip(st.columns(5), ac.suggestions(texte)):
        col.button(mot, key=f"s_{langue}_{mot}", on_click=ecrire, args=(ajouter_mot(texte, mot),), width="stretch")
        col.caption(f"{p:.0%}" if p >= 0.01 else "< 1 %")

    st.subheader("Compléter la phrase")
    c1, c2 = st.columns(2)
    n = c1.slider("Nombre de mots", 1, 20, 8, key=f"n_{langue}")
    crea = c2.slider("Créativité", 0.0, 1.0, 0.0, 0.1, key=f"c_{langue}",
                     help="0 : toujours le mot le plus probable. Plus haut : choix varié parmi les 10 meilleurs mots.")
    if st.button("Compléter", type="primary", key=f"b_{langue}"):
        st.success(ac.completer(texte, n, crea))

    with st.expander("Comparaison des 6 modèles"):
        t = pd.DataFrame(infos["resultats"] + infos["reperes"])
        t["modele"] = t["modele"].map(lambda m: NOMS.get(m, m))
        t = t.set_index("modele")[["top1", "top5", "perplexite"]]
        t.index.name = "Modèle"
        t.columns = ["Bon mot en 1er", "Bon mot parmi 5", "Perplexité"]
        st.dataframe(t.style.format({"Bon mot en 1er": "{:.1%}", "Bon mot parmi 5": "{:.1%}", "Perplexité": "{:.0f}"}, na_rep="–"))
        st.caption(f"Mesuré sur des phrases jamais vues. Données : {infos['source']}, {infos['phrases']} phrases. "
                   "« Bigramme » et « Mot le plus fréquent » sont des méthodes simples, sans réseau de neurones.")


def page_wolof():
    page_completion("wol", "Auto-complétion en wolof")


def page_francais():
    page_completion("fr", "Auto-complétion en français")


st.navigation([
    st.Page(page_sentiment, title="Sentiment des tweets", icon="💬", default=True),
    st.Page(page_francais, title="Français", icon="✍️", url_path="francais"),
    st.Page(page_wolof, title="Wolof", icon="🇸🇳", url_path="wolof"),
]).run()
