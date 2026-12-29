
import math
import re
from collections import defaultdict

import pandas as pd

DATA = "data/cross_platform/linksocial/profiles.parquet"

df = pd.read_parquet(DATA)
train = df[df["split"].astype(str).str.lower() == "train"]

token_platforms = defaultdict(lambda: defaultdict(set))

for _, row in train.iterrows():
    identity = str(row["identity_id"])
    platform = str(row["platform"])
    bio = row["bio"]

    if not isinstance(bio, str):
        continue

    tokens = {
        token.casefold()
        for token in re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", bio)
        if len(token) >= 4
    }

    for token in tokens:
        token_platforms[token][identity].add(platform)

N = train["identity_id"].nunique()
denominator = math.log(N + 1)

rows = []

for token, identity_map in token_platforms.items():
    df_token = len(identity_map)

    support = sum(
        len(platforms) >= 2
        for platforms in identity_map.values()
    )

    recurrence = support / N
    idf = math.log((N + 1) / (df_token + 1)) / denominator
    score = recurrence * idf

    rows.append({
        "token": token,
        "identity_frequency": df_token,
        "cross_platform_support": support,
        "recurrence": recurrence,
        "inverse_identity_frequency": idf,
        "score": score,
    })

scores = pd.DataFrame(rows)

print("\nDATASET")
print("Training identities:", N)
print("Unique tokens:", len(scores))

print("\nSCORE DISTRIBUTION")
print(scores["score"].describe(percentiles=[
    .50, .75, .90, .95, .99, .999
]).to_string())

print("\nTHRESHOLD COUNTS")
for threshold in [0.0001, 0.0005, 0.001, 0.002, 0.005,
                  0.01, 0.02, 0.05]:
    print(
        f"{threshold:>8}: "
        f"{(scores['score'] >= threshold).sum():>6}"
    )

print("\nTOP 50 TOKENS")
print(
    scores.sort_values("score", ascending=False)
    .head(50)
    .to_string(index=False)
)

scores.to_csv(
    "results/protectors/research/fasp_v2/score_diagnostics.csv",
    index=False,
)

