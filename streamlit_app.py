"""Run locally: conda activate smoke && streamlit run streamlit_app.py"""
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

st.set_page_config(page_title="Data demo", layout="wide")
st.title("Synthetic data explorer")

with st.sidebar:
    st.header("Data")
    n = st.slider("Rows", 500, 20000, 2000, step=500)
    noise = st.slider("Noise", 0.1, 3.0, 1.0, step=0.1)
    seed = st.number_input("Seed", value=0, step=1)
    st.header("Model")
    n_estimators = st.slider("Trees", 5, 300, 20, step=5)
    test_frac = st.slider("Test fraction", 0.1, 0.5, 0.25, step=0.05)


@st.cache_data
def make_data(n: int, noise: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "segment": rng.choice(["A", "B", "C"], size=n),
    })
    df["y"] = (df.x1 + 0.5 * df.x2 + rng.normal(scale=noise, size=n) > 0).astype(int)
    return df


MAX_SQL_ROWS = 1000


def run_sandboxed(query: str, data: pd.DataFrame) -> pd.DataFrame:
    """Run visitor SQL on a fresh in-memory DuckDB that can only see `df`.

    No file or network access, settings locked so a query can't undo that,
    and memory/threads capped so one query can't take down the app.
    """
    con = duckdb.connect(":memory:")
    try:
        con.register("df", data)
        con.execute("SET memory_limit = '256MB'")
        con.execute("SET threads = 1")
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        return con.sql(query).limit(MAX_SQL_ROWS).df()
    finally:
        con.close()


df = make_data(n, noise, int(seed))

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Positive rate", f"{df.y.mean():.1%}")
c3.metric("Segments", df.segment.nunique())

tab_data, tab_sql, tab_model = st.tabs(["Data", "SQL (DuckDB)", "Model (LightGBM)"])

with tab_data:
    st.dataframe(df.head(500), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("x1 vs x2, coloured by label")
        st.scatter_chart(df.assign(label=df.y.astype(str)), x="x1", y="x2", color="label")
    with right:
        st.subheader("Distribution of x1")
        counts, edges = np.histogram(df.x1, bins=40)
        st.bar_chart(pd.DataFrame({"count": counts}, index=np.round(edges[:-1], 2)))

with tab_sql:
    default_sql = (
        "SELECT segment, COUNT(*) AS rows, AVG(y) AS positive_rate, AVG(x1) AS mean_x1\n"
        "FROM df GROUP BY segment ORDER BY segment"
    )
    query = st.text_area("Query the dataframe `df` with SQL", default_sql, height=120)
    try:
        st.dataframe(run_sandboxed(query, df), width="stretch")
        st.caption(f"Showing at most {MAX_SQL_ROWS:,} rows.")
    except Exception as e:
        st.error(str(e))

with tab_model:
    split = int(len(df) * (1 - test_frac))
    X = pd.get_dummies(df[["x1", "x2", "segment"]], dtype=float)
    model = lgb.LGBMClassifier(n_estimators=n_estimators, verbose=-1)
    model.fit(X[:split], df.y[:split])
    proba = model.predict_proba(X[split:])[:, 1]
    auc = roc_auc_score(df.y[split:], proba)

    st.metric("Test AUC", f"{auc:.3f}")
    left, right = st.columns(2)
    with left:
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(df.y[split:], proba)
        st.line_chart(pd.DataFrame({"TPR": tpr}, index=pd.Index(fpr, name="FPR")))
    with right:
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(model.feature_importances_, index=X.columns, name="importance"))
