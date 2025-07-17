# dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import stats
try:
    from umap import UMAP
    has_umap = True
except ImportError:
    has_umap = False

import plotly.graph_objects as go
import plotly.express as px

from hdtmm.model import HDTMM

# -----------------------------------------------------------------------------
# 1) Caching loader: unpickle model, read CSV, compute responsibilities, and
#    recompute & attach ll_ and bic_ so they are never None.
# -----------------------------------------------------------------------------
@st.cache(allow_output_mutation=True, show_spinner=False)
def load_model_and_data(model_path: str, data_path: str):
    """
    Returns
    -------
    model : HDTMM               # now has ll_ and bic_ set
    data_with_clusters : pd.DataFrame  # original vars + 'cluster' column
    R     : np.ndarray                # responsibilities (N, M)
    """
    # 1) load your data
    data = pd.read_csv(data_path)

    # 2) unpickle your fitted HDTMM
    model = HDTMM(model_def={}, M=0)
    model.load(model_path)

    # 3) compute responsibilities
    R = model.e_step(data)

    # 4) assign hard clusters
    cluster_id = R.argmax(axis=1)
    data_with_clusters = data.assign(cluster=cluster_id)

    # 5) recompute and store ll_ and bic_
    ll = model.log_likelihood(data)
    bic = model.num_params * np.log(len(data)) - 2 * ll
    model.ll_ = ll
    model.bic_ = bic

    return model, data_with_clusters, R


# -----------------------------------------------------------------------------
# 2) Sidebar controls
# -----------------------------------------------------------------------------
st.sidebar.title("💡 Settings")
model_path    = st.sidebar.text_input("Path to pickled model", "my_hdtmm.pkl")
data_path     = st.sidebar.text_input("Path to data CSV",   "data.csv")
load_clicked  = st.sidebar.button("Load model & data")


# -----------------------------------------------------------------------------
# 3) Initialize session_state flags
# -----------------------------------------------------------------------------
if "loaded" not in st.session_state:
    st.session_state.loaded = False


# -----------------------------------------------------------------------------
# 4) Handle load button
# -----------------------------------------------------------------------------
if load_clicked:
    try:
        model, data, R = load_model_and_data(model_path, data_path)
    except Exception as e:
        st.sidebar.error(f"❌ Load failed: {e}")
        st.session_state.loaded = False
    else:
        st.session_state.model  = model
        st.session_state.data   = data
        st.session_state.R      = R
        st.session_state.loaded = True


# -----------------------------------------------------------------------------
# 5) Guard: stop until model & data are loaded
# -----------------------------------------------------------------------------
if not st.session_state.loaded:
    st.write("🔹 Please specify paths and click **Load model & data**")
    st.stop()


# -----------------------------------------------------------------------------
# 6) Main App (now safe to assume model.ll_ and model.bic_ are floats)
# -----------------------------------------------------------------------------
model = st.session_state.model
data  = st.session_state.data
R     = st.session_state.R

# sidebar var‐selector
all_vars = list(model.components.keys())
plot_options = ["<all>"] + all_vars
if "plot_var" not in st.session_state:
    st.session_state.plot_var = "<all>"

st.session_state.plot_var = st.sidebar.selectbox(
    "Variable to plot",
    options=plot_options,
    index=plot_options.index(st.session_state.plot_var),
)
plot_var = st.session_state.plot_var


st.title("📊 HDTMM Dashboard")

# --- 6.1 Model Summary ---
st.header("🔎 Model Summary")
df_pi = pd.DataFrame({
    "cluster": np.arange(model.M),
    "weight" : model.initial_pi
})
fig_pi = px.pie(df_pi, names="cluster", values="weight", title="Mixture Weights π")
st.plotly_chart(fig_pi, use_container_width=True)

# ll_ and bic_ are now valid floats, so {:.2f} won’t crash
st.markdown(
    f"- Final log-likelihood: **{model.ll_:.2f}**  \n"
    f"- BIC: **{model.bic_:.2f}**"
)

# --- 2) Data Preview ---
st.header("📋 Data Preview")
st.write("First 10 rows of the original dataset:")
st.dataframe(data.head(10), use_container_width=True)


# --- 6.3 Per-Cluster Distribution ---
st.header("📈 Per-Cluster Distribution")
if plot_var != "<all>":
    comps = model.components[plot_var]
    for k, comp in enumerate(comps):
        st.subheader(f"{plot_var} — cluster {k}")
        if hasattr(comp, "probs"):
            # Categorical
            df = (
                pd.DataFrame.from_dict(comp.probs, orient="index", columns=["p"])
                  .reset_index()
                  .rename(columns={"index": "category"})
            )
            fig = px.bar(df, x="category", y="p",
                         title=f"Categorical (missp={comp.missp:.2f})")
        elif hasattr(comp, "_pmf"):
            # Ordered
            xs = np.arange(comp.minv, comp.maxv + 1)
            pmf = comp._pmf()
            fig = px.bar(x=xs, y=pmf,
                         labels={"x": plot_var, "y": "pmf"},
                         title=f"Ordered (missp={comp.missp:.2f})")
        else:
            # Continuous / Inflated
            vals = data[plot_var].dropna().astype(float)

            # 1) Zero-Inflated GammaDist ?
            if hasattr(comp, "p_zero"):
                # discrete spike at 0
                p0 = comp.p_zero

                # continuous support strictly > 0
                pos = data[plot_var].dropna().astype(float)
                x_min = pos[pos > 0].min()
                x_max = pos.max()
                xs = np.linspace(x_min, x_max, 300)

                # pure Gamma pdf (area = 1)
                pure_pdf = stats.gamma(comp.shape, scale=comp.scale).pdf(xs)

                # weight by mixture mass (1 − p_zero)
                pdf = (1.0 - p0) * pure_pdf

                # build figure
                fig = go.Figure()
                # bar for the atom at zero
                fig.add_trace(go.Bar(
                    x=[0.0],
                    y=[p0],
                    width= (x_max - x_min) * 0.005,  # tiny bar width
                    name="P(X=0)",
                    marker_color="lightgrey"
                ))
                # line for the continuous density
                fig.add_trace(go.Scatter(
                    x=xs,
                    y=pdf,
                    mode="lines",
                    name="density",
                    line=dict(color="firebrick")
                ))
                fig.update_layout(
                    title=f"Zero-Inflated Gamma (missp={comp.missp:.2f}, p_zero={p0:.2f})",
                    xaxis_title=plot_var,
                    yaxis_title="density",
                    bargap=0.02,
                )

            # 2) One-Inflated LogisticDist ?
            elif hasattr(comp, "p_one"):
                # Discrete mass at 1
                p1 = comp.p_one

                # Continuous support in (0,1)
                eps = 1e-6
                xs_cont = np.linspace(eps, 1 - eps, 200)
                ll_cont = comp.loglike(pd.Series(xs_cont), miss_inform=False)
                pdf_cont = np.exp(ll_cont)
                pdf_cont /= np.trapz(pdf_cont, xs_cont)
                pdf_cont *= (1 - p1)

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=[1.0], y=[p1],
                    name="P(X=1)",
                    marker_color="lightgrey"
                ))
                fig.add_trace(go.Scatter(
                    x=xs_cont, y=pdf_cont,
                    mode="lines",
                    name="density"
                ))
                fig.update_layout(
                    title=f"Inflated Logistic (missp={comp.missp:.2f})",
                    xaxis_title=plot_var,
                    yaxis_title="density"
                )

            # 3) Pure‐continuous (RealDist, etc)
            else:
                xs = np.linspace(vals.min(), vals.max(), 200)
                ll = comp.loglike(pd.Series(xs), miss_inform=False)
                pdf = np.exp(ll)
                pdf /= np.trapz(pdf, xs)
                fig = px.line(
                    x=xs, y=pdf,
                    labels={"x": plot_var, "y": "density"},
                    title=f"Continuous (missp={comp.missp:.2f})"
                )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.write("Select a variable in the sidebar to see per-cluster distributions.")


# --- 6.4 KL Posterior Split ---
import pandas as pd
import plotly.express as px

# --- KL Posterior Split with full‐posterior line ---
st.header("📊 KL Posterior Split")

if st.button("Run KL Split"):
    # 1) compute full & per‐var KL
    kl_full, kl_per_var = model.kl_posterior_split(data)

    st.markdown(f"**Total posterior entropy** (full data): {kl_full:.3f} bits")

    # 2) build DataFrame and sort ascending
    df_kl = (
        pd.DataFrame.from_dict(kl_per_var, orient="index", columns=["KL_bits"])
          .reset_index()
          .rename(columns={"index": "Variable"})
          .sort_values("KL_bits", ascending=True)
    )

    # 3) bar chart, preserving the sorted order
    fig = px.bar(
        df_kl,
        x="Variable",
        y="KL_bits",
        title="Average KL Divergence\n(full vs single‐variable posterior)",
        labels={"KL_bits": "Avg KL (bits)"},
        text="KL_bits",
        category_orders={"Variable": df_kl["Variable"].tolist()}
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")

    # 4) add horizontal line for kl_full
    fig.add_hline(
        y=kl_full,
        line_dash="dash",
        line_color="firebrick",
        annotation_text=f"Full posterior entropy: {kl_full:.2f} bits",
        annotation_position="top right",
    )

    # 5) tighten up layout
    fig.update_layout(
        yaxis=dict(range=[0, max(df_kl["KL_bits"].max(), kl_full) * 1.1]),
        uniformtext_minsize=8,
        uniformtext_mode="hide"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.write("Click **Run KL Split** to compute and display variable‐wise KL divergences.")

# --- 6.5 Conditional Prediction Demo ---
st.header("🔄 Conditional Prediction")
given = st.multiselect("Given variables", options=all_vars)
if given:
    raw = data.drop(columns="cluster")
    preds = model.conditional_predict(raw, given)
    st.write("Conditional expected values for remaining vars (first 5 rows):")
    st.dataframe(preds.head())

# -----------------------------------------------------------------------------
# 6.6 2D Model Space Visualization
# -----------------------------------------------------------------------------
st.header("🔍 2D Model‐Space Embedding")

# 1) embedding method selector
methods = ["PCA", "t-SNE"]
if has_umap:
    methods.append("UMAP")
else:
    st.sidebar.warning("Install `umap-learn` to enable UMAP")

method = st.sidebar.selectbox("Embedding method", methods)

# Optional hyperparameters
if method == "PCA":
    pass  # PCA has no extra sliders here
elif method == "t-SNE":
    perplexity     = st.sidebar.slider("t-SNE: perplexity", 5, 50, 30)
    learning_rate  = st.sidebar.slider("t-SNE: learning rate", 10, 1000, 200)
    tsne_max_iter      = st.sidebar.slider("t-SNE: max_iter", 250, 2000, 1000, step=50)
else:  # UMAP
    n_neighbors = st.sidebar.slider("UMAP: n_neighbors", 5, 50, 15)
    min_dist    = st.sidebar.slider("UMAP: min_dist", 0.0, 0.99, 0.1, step=0.01)

# 3) compute embedding
# responsibilities matrix R already in memory (N × M)
if method == "PCA":
    emb = PCA(n_components=2)
    coords = emb.fit_transform(R)
    x_label = f"PC1 ({100*emb.explained_variance_ratio_[0]:.1f}% var)"
    y_label = f"PC2 ({100*emb.explained_variance_ratio_[1]:.1f}% var)"

elif method == "t-SNE":
    emb = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate=learning_rate,
        max_iter=tsne_max_iter,
        random_state=42,
        init="pca"              # often helps convergence
    )
    coords = emb.fit_transform(R)
    x_label, y_label = "t-SNE1", "t-SNE2"

else:  # UMAP
    emb = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42
    )
    coords = emb.fit_transform(R)
    x_label, y_label = "UMAP1", "UMAP2"

# 4) prepare DataFrame and Plot
df_embed = pd.DataFrame(coords, columns=[x_label, y_label])
df_embed["cluster"] = data["cluster"].astype(str)

centroids = (
    df_embed
    .groupby("cluster")[[x_label, y_label]]
    .mean()
    .reset_index()
)

fig = px.scatter(
    df_embed,
    x=x_label,
    y=y_label,
    color="cluster",
    title=f"2D {method} of Posterior Responsibilities",
    opacity=0.6,
)

# Overlay centroids
fig.add_trace(
    go.Scatter(
        x=centroids[x_label],
        y=centroids[y_label],
        mode="markers+text",
        marker=dict(symbol="x", size=12, color="black"),
        text=centroids["cluster"],
        textposition="top center",
        name="centroids"
    )
)

fig.update_layout(
    legend_title="Cluster",
    xaxis_title=x_label,
    yaxis_title=y_label,
)

st.plotly_chart(fig, use_container_width=True)
