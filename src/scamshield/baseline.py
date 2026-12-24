"""Baseline: TF-IDF and logistic regression, against a keyword rule."""
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

from .data import ROOT, TABLE, normalise

RULE = re.compile(r"kyc|otp|lottery|prize|won\b|winner|blocked|suspend|verify|urgent|click|refund|claim|_url_|लॉटरी|इनाम|ब्लॉक|तुरंत")


def build(c):
    # \S+ and not \w+, which would cut Hindi words at their vowel signs.
    return make_pipeline(
        make_union(TfidfVectorizer(preprocessor=normalise, token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(preprocessor=normalise, analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        LogisticRegression(alpha=1 / c, class_weight="balanced", max_iter=2000))


def best_threshold(y, p):
    prec, rec, th = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(th[f1[:-1].argmax()])


def score(y, yes, p=None):
    y, yes = np.asarray(y), np.asarray(yes)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yes, average="binary", zero_division=0)
    out = {"messages": len(y), "scams": int(y.sum()), "precision": pr, "recall": rc, "f1": f1,
           "false_alarm_rate": float(yes[y == 0].mean()) if (y == 0).any() else None}
    if p is not None and 0 < y.sum() < len(y):
        out["roc_auc"], out["average_precision"] = roc_auc_score(y, p), average_precision_score(y, p)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def f1_interval(y, yes, n=2000):
    y, yes, rng = np.asarray(y), np.asarray(yes), np.random.default_rng(0)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        s.append(2 * (y[i] & yes[i]).sum() / max(y[i].sum() + yes[i].sum(), 1))
    return [round(float(v), 4) for v in np.percentile(s, [2.5, 97.5])]


def groups(d):
    yield "real", d.origin == "real"
    yield "ai", d.origin == "ai"
    for s in sorted(d.source.unique()):
        yield f"source {s}", d.source == s
    for l in sorted(set(d.language) - {"unlabelled"}):
        yield f"ai language {l}", d.language == l


def main():
    d = pd.read_csv(TABLE)
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    report = {"counts": {s: int((d.split == s).sum()) for s in ("train", "val", "test")}, "models": {}}
    for name, train in {"real_only": tr[tr.origin == "real"], "real_and_ai": tr}.items():
        fits = []
        for c in (0.3, 1, 3, 10):
            m = build(c).fit(train.text, train.label)
            p = m.predict_proba(va.text)[:, 1]
            # Real and AI-written validation messages count equally.
            ap = np.mean([average_precision_score(va.label[g], p[g]) for g in ((va.origin == o).to_numpy() for o in ("real", "ai"))])
            fits.append((ap, c, m, best_threshold(va.label, p)))
        ap, c, m, th = max(fits, key=lambda f: f[0])
        p = m.predict_proba(te.text)[:, 1]
        res = {k: score(te.label[g], p[g.to_numpy()] >= th, p[g.to_numpy()]) for k, g in groups(te)}
        for k in ("real", "ai"):
            g = (te.origin == k).to_numpy()
            res[k]["f1_95ci"] = f1_interval(te.label[g], (p[g] >= th).astype(int))
        report["models"][name] = {"C": c, "threshold": round(th, 4), "trained_on": len(train), "validation_ap": round(float(ap), 4), "test": res}
        if name == "real_and_ai":
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump({"model": m, "threshold": th}, ROOT / "models/baseline.joblib")
            wrong = te.assign(p=p)[(p >= th) != (te.label == 1)]
            wrong.to_csv(ROOT / "data/baseline_mistakes.csv", index=False, encoding="utf-8")
    rule = te.text.map(lambda t: bool(RULE.search(normalise(t)))).to_numpy()
    report["keyword_rule"] = {k: score(te.label[g], rule[g.to_numpy()]) for k, g in groups(te)}
    (ROOT / "reports/baseline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
