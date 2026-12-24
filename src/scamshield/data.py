"""Load both datasets into one table: text, label (1 = scam), split, origin, language, source."""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
RAW, TABLE = ROOT / "data/raw", ROOT / "data/messages.csv"
KAVACH = {"train_combined": "train", "val_real": "val", "test_real": "test", "synthetic_test": "test"}
NEAR = 0.85


def normalise(text):
    """Hide links and numbers, which are written differently in each dataset."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"\S*://\S*|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|in|co|net|org|info|xyz|ly|me|top|site|online|app)\b\S*|<url>", " _url_ ", t)
    t = re.sub(r"<[a-z_]+>", " _num_ ", t)
    t = re.sub(r"\+?\d[\d,.\-]*", " _num_ ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_kavach():
    rows = []
    for name, split in KAVACH.items():
        for line in open(RAW / "kavach" / f"{name}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            verdict, parts = json.loads(r["completion"])["verdict"], r["source"].split(":")
            # "suspicious" is neither class; a mismatch means the label is doubtful.
            if verdict == "suspicious" or (len(parts) == 3 and parts[1] != verdict):
                continue
            real = parts[0] == "real"
            # Only the message is kept: sender and channel give away which rows are AI-written.
            rows.append({"text": r["prompt"].split("\nMessage: ", 1)[1], "label": int(verdict == "scam"),
                         "kind": verdict, "split": split, "origin": "real" if real else "ai",
                         "language": "unlabelled" if real or len(parts) < 3 else parts[2],
                         "source": f"kavach:{parts[1]}" if real else "kavach:ai"})
    return pd.DataFrame(rows)


def load_indian(seed=0):
    d = pd.read_csv(RAW / "indian_scam_sms/synthetic_audited.csv")
    names = {"en": "english", "hi": "hindi"}
    split = np.random.default_rng(seed).choice(["train", "val", "test"], len(d), p=[.7, .15, .15])
    return pd.DataFrame({"text": d.text, "label": (d.label == "scam").astype(int), "kind": d.label, "split": split,
                         "origin": "ai", "language": d.language.map(lambda x: names.get(x, x)), "source": "indian:ai"})


def drop_near_copies(d):
    """Keep one of each group of near-copies, preferring test, then val, then train."""
    d = d.assign(rank=d.split.map({"test": 0, "val": 1, "train": 2})).sort_values("rank", kind="stable")
    d = d[d.text.map(normalise).str.len() > 0].reset_index(drop=True)
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(d.text.map(normalise))
    near = NearestNeighbors(radius=1 - NEAR, metric="cosine").fit(x).radius_neighbors(x, return_distance=False)
    keep = np.ones(len(d), bool)
    for i, others in enumerate(near):
        if keep[i]:
            keep[[j for j in others if j > i]] = False
    return d[keep].drop(columns="rank").reset_index(drop=True)


def main():
    d = pd.concat([load_kavach(), load_indian()], ignore_index=True)
    out = drop_near_copies(d)
    out.to_csv(TABLE, index=False, encoding="utf-8")
    print(f"{len(d)} messages, {len(d) - len(out)} near-copies removed, {len(out)} kept")
    print(out.groupby(["origin", "split", "kind"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
