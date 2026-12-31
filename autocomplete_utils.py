"""Outils d'auto-complétion partagés par les notebooks et par l'application Streamlit."""
import re
import unicodedata

import numpy as np

LETTRE = r"[^\W\d_]"  # une lettre, accents et lettres wolof compris (ë, ñ, ŋ, à, ó...)


def nettoyer(texte):
    """Minuscules, sans lien, ponctuation ni chiffre. « l'école » devient « l' école » (deux mots)."""
    texte = unicodedata.normalize("NFC", str(texte)).lower().replace("’", "'").replace("‘", "'")
    texte = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", texte)
    mots = re.findall(rf"{LETTRE}+(?:-{LETTRE}+)*(?:'(?={LETTRE}|$))?", texte)
    return " ".join(mots)


def decouper_phrases(texte):
    """Coupe un texte en phrases, puis nettoie chacune."""
    phrases = [nettoyer(p) for p in re.split(r"[.!?;:\n]+", str(texte))]
    return [p for p in phrases if p]


class Autocompleteur:
    """Propose le mot suivant à partir d'un modèle Keras et de son vocabulaire (mot -> indice)."""

    def __init__(self, modele, word_index, max_len):
        self.modele, self.word_index, self.max_len = modele, word_index, max_len
        self.index_word = {i: m for m, i in word_index.items()}
        self.oov = word_index["<oov>"]  # indice des mots inconnus

    def probabilites(self, texte):
        ids = [self.word_index.get(m, self.oov) for m in nettoyer(texte).split()][-self.max_len:]
        x = np.zeros((1, self.max_len), dtype="int32")  # padding « pre » : des zéros à gauche
        if ids:
            x[0, -len(ids):] = ids
        p = np.array(self.modele(x, training=False))[0].astype("float64")
        p[[0, self.oov]] = 0  # ne jamais proposer le remplissage ni « mot inconnu »
        return p / p.sum()

    def suggestions(self, texte, k=5):
        p = self.probabilites(texte)
        return [(self.index_word[i], float(p[i])) for i in np.argsort(p)[::-1][:k]]

    def completer(self, texte, nb_mots=8, creativite=0.0, seed=None):
        """creativite = 0 : toujours le mot le plus probable. Sinon, tirage parmi les 10 meilleurs."""
        rng = np.random.default_rng(seed)
        texte = texte.rstrip()
        for _ in range(int(nb_mots)):
            p = self.probabilites(texte)
            if creativite <= 0:
                i = int(np.argmax(p))
            else:
                top = np.argsort(p)[::-1][:10]
                w = np.power(p[top], 1.0 / creativite)
                i = int(rng.choice(top, p=w / w.sum()))
            texte = ajouter_mot(texte, self.index_word[i])
        return texte


def ajouter_mot(texte, mot):
    """Ajoute un mot, sans espace après une apostrophe (l' + école -> l'école)."""
    texte = texte.rstrip()
    colle = not texte or texte.endswith(("'", "’"))
    return texte + ("" if colle else " ") + mot
