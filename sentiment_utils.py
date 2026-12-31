import re, html


def clean_text(text):
    text = html.unescape(str(text))
    text = text.replace('\\', ' ')                                      # barres obliques inverses de l'export
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)                   # liens
    text = re.sub(r'@\w+', ' ', text)                                    # mentions
    text = re.sub(r'#', ' ', text)                                       # on garde le mot du hashtag
    text = re.sub(r'&\s*(lt|gt|amp)\s*;?', ' ', text)                    # entités HTML cassées ("& lt;")
    text = re.sub(r'(?<!\w)[:;=]-?[)dp](?!\w)|\^\^', ' smileypositif ', text)   # :) ;) :D :p ^^
    text = re.sub(r"(?<!\w)[:;=]-?[(/|](?!\w)|:'\(", ' smileynegatif ', text)   # :( :/ :'(
    text = re.sub(r'<\s?/?\s?3', ' coeur ', text)                        # <3
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)                           # trooop -> troop
    text = re.sub(r"[^a-zàâäçéèêëîïôöùûüÿœæ' ]", ' ', text)              # lettres et apostrophes seulement
    text = text.replace("'", "' ")                                      # j'aime -> j' aime
    text = re.sub(r'\s+', ' ', text).strip()                             # espaces en trop
    return text
