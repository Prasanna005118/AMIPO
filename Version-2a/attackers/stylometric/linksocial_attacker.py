"""Biography-only LINKSOCIAL stylometric attacker."""
from pathlib import Path
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PAIR_COLS = ["pair_id", "split", "platform_pair", "identity_a", "identity_b",
             "profile_a", "profile_b", "label", "negative_type"]
STYLE_NAMES = ["log_chars", "log_words", "log_sentences", "chars_per_word",
 "mean_word_len", "std_word_len", "type_token_ratio", "punctuation_rate",
 "uppercase_rate", "digit_rate", "comma_rate", "period_rate", "exclamation_rate",
 "question_rate", "semicolon_rate", "colon_rate", "mention_rate", "hashtag_rate",
 "long_word_rate", "short_word_rate"]

def clean(x):
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()

def style(text):
    words = re.findall(r"\b[\w']+\b", text, flags=re.UNICODE)
    n = max(len(words), 1)
    lens = np.asarray([len(w) for w in words], dtype=np.float32)
    chars = max(len(text), 1)
    alpha = max(sum(c.isalpha() for c in text), 1)
    return np.asarray([
        np.log1p(len(text)), np.log1p(len(words)),
        np.log1p(len([s for s in re.split(r"[.!?]+", text) if s.strip()])),
        len(text)/n, float(lens.mean()) if len(lens) else 0.,
        float(lens.std()) if len(lens) else 0.,
        len(set(w.lower() for w in words))/n,
        sum(c in ",.;:!?-'\"()[]{}" for c in text)/chars,
        sum(c.isupper() for c in text)/alpha,
        sum(c.isdigit() for c in text)/chars,
        text.count(",")/chars, text.count(".")/chars, text.count("!")/chars,
        text.count("?")/chars, text.count(";")/chars, text.count(":")/chars,
        text.count("@")/chars, text.count("#")/chars,
        sum(len(w)>=7 for w in words)/n, sum(len(w)<=3 for w in words)/n
    ], dtype=np.float32)

class LinkSocialStylometricAttacker:
    """Pair classifier using only biography text; no other profile fields."""
    def __init__(self, root=".", profiles_path=None, pairs_path=None,
                 seed=42, c=1.0, max_char_features=12000, max_word_features=6000):
        self.root = Path(root).resolve()
        d = self.root / "data/cross_platform/linksocial"
        self.profiles_path = Path(profiles_path) if profiles_path else d/"profiles.parquet"
        self.pairs_path = Path(pairs_path) if pairs_path else d/"identity_pairs.parquet"
        self.seed, self.c = seed, c
        self.max_char_features, self.max_word_features = max_char_features, max_word_features
        self.char_vec = self.word_vec = self.model = None
        self.threshold = 0.0

    def load(self, profiles_path=None):
        p = pd.read_parquet(profiles_path or self.profiles_path)
        q = pd.read_parquet(self.pairs_path)
        if not {"profile_file","bio"}.issubset(p.columns):
            raise ValueError("profiles.parquet needs profile_file and bio")
        if not set(PAIR_COLS).issubset(q.columns):
            raise ValueError(f"identity_pairs.parquet missing {set(PAIR_COLS)-set(q.columns)}")
        if p.profile_file.duplicated().any() or q.pair_id.duplicated().any():
            raise ValueError("Duplicate profile_file or pair_id")
        if not set(q.split.unique()).issubset({"train","validation","test"}):
            raise ValueError("Unexpected split labels")
        lookup = p.set_index("profile_file")
        missing = (set(q.profile_a)|set(q.profile_b))-set(lookup.index)
        if missing:
            raise ValueError(f"{len(missing)} pair endpoints absent from profiles")
        if "split" in p:
            for col in ("profile_a","profile_b"):
                if not q[col].map(lookup["split"]).eq(q.split).all():
                    raise ValueError(f"{col} endpoint split does not match pair split")
        return p, q

    def fit_vectorizers(self, profiles, pairs):
        ids = set(pairs.loc[pairs.split=="train","profile_a"])
        ids.update(pairs.loc[pairs.split=="train","profile_b"])
        texts = profiles.loc[profiles.profile_file.isin(ids),"bio"].map(clean).tolist()
        texts = [t for t in texts if t]
        if len(texts)<10: raise ValueError("Too few nonempty training biographies")
        self.char_vec = TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=2,
            max_features=self.max_char_features,sublinear_tf=True,dtype=np.float32)
        self.char_vec.fit(texts)
        self.word_vec = TfidfVectorizer(ngram_range=(1,2),min_df=2,
            max_features=self.max_word_features,sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",dtype=np.float32)
        try: self.word_vec.fit(texts)
        except ValueError: self.word_vec = None

    def features(self, profiles, pairs, fit_vectorizers=False):
        if fit_vectorizers: self.fit_vectorizers(profiles,pairs)
        if self.char_vec is None: raise RuntimeError("Fit vectorizers first")
        lookup = dict(zip(profiles.profile_file,profiles.bio.map(clean)))
        a = pairs.profile_a.map(lookup).tolist()
        b = pairs.profile_b.map(lookup).tolist()
        if any(x is None for x in a+b): raise ValueError("Missing biography endpoint")
        ac,bc = self.char_vec.transform(a),self.char_vec.transform(b)
        char_cos = np.asarray(ac.multiply(bc).sum(axis=1)).ravel()
        if self.word_vec is not None:
            aw,bw=self.word_vec.transform(a),self.word_vec.transform(b)
            word_cos=np.asarray(aw.multiply(bw).sum(axis=1)).ravel()
        else: word_cos=np.zeros(len(pairs),dtype=np.float32)
        sa=np.vstack([style(x) for x in a]); sb=np.vstack([style(x) for x in b])
        la=np.asarray([len(x) for x in a],dtype=np.float32)
        lb=np.asarray([len(x) for x in b],dtype=np.float32)
        return np.nan_to_num(np.column_stack([char_cos,word_cos,la,lb,np.abs(la-lb),
            np.abs(sa-sb),(sa+sb)/2,sa*sb]),nan=0.,posinf=0.,neginf=0.).astype(np.float32)

    def fit(self, profiles, pairs):
        train=pairs[pairs.split=="train"].reset_index(drop=True)
        x=self.features(profiles,train,fit_vectorizers=True)
        y=train.label.astype(int).to_numpy()
        self.model=make_pipeline(StandardScaler(),LinearSVC(C=self.c,
            class_weight="balanced",random_state=self.seed))
        self.model.fit(x,y)
        return self

    def score(self, profiles, pairs):
        if self.model is None: raise RuntimeError("Attacker not fitted")
        return self.model.decision_function(self.features(profiles,pairs))

    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        joblib.dump({"model":self.model,"char_vec":self.char_vec,
            "word_vec":self.word_vec,"threshold":self.threshold},path)
