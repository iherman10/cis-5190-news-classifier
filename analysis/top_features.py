# =============================================================================
# Top 10 LR feature weights (paper Figure 2)
# =============================================================================
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
REPO_ROOT = os.path.dirname(_here) if os.path.basename(_here) == "analysis" else _here
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

import portfolio_charts as pc

sys.path.insert(0, os.path.join(REPO_ROOT, "analysis"))
from chart_targets import save_chart
from preprocess import prepare_data, style_branch

pc.apply()

#________
X, y = prepare_data("data/expanded_headlines.csv")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#________
pipeline = Pipeline([
    ("branches", FeatureUnion([
        ("text", FeatureUnion([
            ("words", TfidfVectorizer(analyzer="word", token_pattern=r"\[?[\w]{2,}\]?",
                                      ngram_range=(1, 2), max_features=5000)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 6),
                                      max_features=2500)),
        ])),
        ("style", style_branch),
    ])),
    ("scaler", MaxAbsScaler()),
    ("clf", LogisticRegression(C=1, solver="saga", max_iter=1000, random_state=42)),
]).fit(X_train, y_train)

#________
weights = pd.Series(
    pipeline.named_steps["clf"].coef_[0],
    index=pipeline.named_steps["branches"].get_feature_names_out(),
)
top = weights.reindex(weights.abs().sort_values(ascending=False).index).head(10)
print(top.round(3))

#________
STYLE_LABELS = {
    "len": "Headline length",
    "n_periods": "Period count",
    "n_caps": "Capital letter count",
    "n_allcaps": "All-caps word count",
    "has_US": "Uses “US”",
}


def pretty_feature(name):
    kind, _, token = name.replace("text__", "").partition("__")
    if kind == "style":
        return f"Style · {STYLE_LABELS.get(token, token)}"
    if kind == "words":
        return f"Word · {token}"
    return f"Characters · “{token}”"


#________
def plot_top_features(top, filename):
    save_chart(lambda: draw_top_features(top), f"figures/{filename}", paper=True)


def draw_top_features(top):
    df = top.sort_values().rename(pretty_feature)
    fox_color, nbc_color = pc.palette(2)
    colors = np.where(df.values > 0, fox_color, nbc_color)

    fig, ax = pc.figure(aspect=0.62)
    ax.barh(df.index, df.values, height=0.65, color=colors)
    ax.axvline(0, color=pc.ink("muted"), lw=0.9, zorder=1)
    ax.margins(x=0.03)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.set(xlabel="Logistic regression coefficient", ylabel=None)
    ax.legend(
        handles=[Patch(color=fox_color, label="Pushes toward Fox News"),
                 Patch(color=nbc_color, label="Pushes toward NBC")],
        loc="lower right",
    )

    pc.title(
        fig,
        "Style features hold five of the ten largest weights",
        "Top 10 coefficients by absolute weight, tuned logistic regression on Hybrid v2 + style",
    )
    pc.note(fig, "Fit on the 80% training split; features scaled to [−1, 1] before fitting.")
    return fig


plot_top_features(top, "top_features")
