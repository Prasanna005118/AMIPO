
import math
import re
from collections import defaultdict

import pandas as pd
from nltk import pos_tag
from nltk.corpus import wordnet, stopwords
from nltk.wsd import lesk

DATA = "data/cross_platform/linksocial/profiles.parquet"
OUTPUT = "results/protectors/research/fasp_v2"

THRESHOLD = 0.001

df = pd.read_parquet(DATA)
train = df[df["split"].astype(str).str.lower() == "train"]

token_platforms = defaultdict(lambda: defaultdict(set))
token_contexts = defaultdict(list)

for _, row in train.iterrows():
    identity = str(row["identity_id"])
    platform = str(row["platform"])
    bio = row["bio"]

    if not isinstance(bio, str):
        continue

    words = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", bio)
    normalised = [w.casefold() for w in words]

    tagged = pos_tag(words)

    for word, (surface, tag) in zip(normalised, tagged):
        if len(word) < 4:
            continue

        token_platforms[word][identity].add(platform)
        if len(token_contexts[word]) < 5:
            token_contexts[word].append((normalised, tag))

N = train["identity_id"].nunique()
denominator = math.log(N + 1)
stop_words = set(stopwords.words("english"))

rows = []

for token, identity_map in token_platforms.items():
    df_token = len(identity_map)
    support = sum(len(p) >= 2 for p in identity_map.values())

    score = (
        support / N
        * math.log((N + 1) / (df_token + 1))
        / denominator
    )

    if score < THRESHOLD:
        continue

    contexts = token_contexts[token]
    observed_tags = sorted({tag for _, tag in contexts})

    wn_pos_map = {
        "NN": wordnet.NOUN,
        "VB": wordnet.VERB,
        "JJ": wordnet.ADJ,
        "RB": wordnet.ADV,
    }

    candidate_synonyms = set()
    senses_found = 0

    for context, tag in contexts:
        wn_pos = next(
            (value for prefix, value in wn_pos_map.items()
             if tag.startswith(prefix)),
            None,
        )

        if wn_pos is None:
            continue

        sense = lesk(context, token, pos=wn_pos)

        if sense is None:
            continue

        senses_found += 1

        for lemma in sense.lemmas():
            candidate = lemma.name().replace("_", " ").casefold()

            if candidate.isalpha() and candidate != token:
                candidate_synonyms.add(candidate)

    rows.append({
        "token": token,
        "score": score,
        "identity_frequency": df_token,
        "cross_platform_support": support,
        "observed_pos": ",".join(observed_tags),
        "stopword": token in stop_words,
        "lesk_senses_found": senses_found,
        "candidate_synonyms": "; ".join(sorted(candidate_synonyms)),
        "candidate_count": len(candidate_synonyms),
    })

result = pd.DataFrame(rows).sort_values("score", ascending=False)

result.to_csv(f"{OUTPUT}/candidate_audit.csv", index=False)

print("Eligible tokens:", len(result))
print("Stopwords:", int(result["stopword"].sum()))
print("Tokens with a Lesk sense:", int((result["lesk_senses_found"] > 0).sum()))
print("Tokens with candidate synonyms:", int((result["candidate_count"] > 0).sum()))

print("\nTOP 60 CANDIDATES")
print(result.head(60).to_string(index=False))
print(f"\nSaved to {OUTPUT}/candidate_audit.csv")

