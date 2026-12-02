"""
app.py

Biomedical PCA Lab
Interactive Dimensionality Reduction & Research Explorer
BTech Academic Project (Phases 1-7)

Built with Streamlit & Plotly.
"""

from pathlib import Path
import sys
from typing import Dict, Optional
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score

# Ensure dashboard directory is in sys.path
dashboard_dir = Path(__file__).resolve().parent
if str(dashboard_dir) not in sys.path:
    sys.path.insert(0, str(dashboard_dir))

from utils import (
    CLASS_COLORS,
    METHOD_COLORS,
    THEME_COLORS,
    init_session_state,
    load_all_results_data,
    load_dataset_cached,
    compute_pca_scores_cached
)

from components import (
    inject_custom_css,
    render_header,
    render_metric_card,
    render_why_card,
    render_graph_explanation_card
)

# -----------------------------------------------------------------------------
# Streamlit App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Biomedical PCA Lab — Dimensionality Reduction & Research Explorer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_custom_css()
init_session_state()

# Load all precomputed experimental results
results = load_all_results_data()

# -----------------------------------------------------------------------------
# Sidebar Navigation (Exactly Two Top-Level Groups)
# -----------------------------------------------------------------------------
st.sidebar.markdown("### 🧬 Biomedical PCA Lab")
st.sidebar.caption("Interactive Dimensionality Reduction & Research Explorer")

# Top-level group selector
nav_group_options = ["Research Lab", "Research Explained"]
active_group_idx = 0 if st.session_state["nav_group"] == "Research Lab" else 1

selected_group = st.sidebar.radio(
    "Navigation Mode",
    nav_group_options,
    index=active_group_idx,
    help="Switch between interactive research tools and in-depth scientific explanations."
)
st.session_state["nav_group"] = selected_group

st.sidebar.markdown("---")

# Page selectors per group
if selected_group == "Research Lab":
    lab_pages = [
        "Dataset Explorer",
        "PCA Playground",
        "Classification Results"
    ]
    cur_lab_idx = 0
    if st.session_state["lab_page"] in lab_pages:
        cur_lab_idx = lab_pages.index(st.session_state["lab_page"])

    selected_page = st.sidebar.radio(
        "Research Lab Pages",
        lab_pages,
        index=cur_lab_idx
    )
    st.session_state["lab_page"] = selected_page

else:  # Research Explained
    explained_pages = [
        "Research Problem",
        "Dataset & Methodology",
        "Understanding Graphs",
        "Experiments & Discoveries",
        "Conclusions & Limitations"
    ]
    cur_exp_idx = 0
    if st.session_state["explained_page"] in explained_pages:
        cur_exp_idx = explained_pages.index(st.session_state["explained_page"])

    selected_page = st.sidebar.radio(
        "Research Explained Pages",
        explained_pages,
        index=cur_exp_idx
    )
    st.session_state["explained_page"] = selected_page

st.sidebar.markdown("---")

# Cohort Profile Card in Sidebar
st.sidebar.markdown("#### 📊 Dataset Profile")
st.sidebar.markdown("""
- **Dataset:** `Brain GSE50161`
- **Samples ($N$):** 130
- **Features ($P$):** 54,675 probe sets
- **Tissue Classes:** 5 categories
- **Ratio ($P/N$):** 420.6 : 1
- **Max PCA Rank:** 129
""")
st.sidebar.caption("Transformed/normalized expression measurements (log2 scale unverified).")


# =============================================================================
# RESEARCH LAB — 1. DATASET EXPLORER
# =============================================================================

def render_dataset_explorer():
    render_header(
        title="Dataset Explorer",
        subtitle="Inspect cohort composition, feature dimensions, and expression profile before PCA.",
        badge="Research Lab — Page 1"
    )

    X, y = load_dataset_cached()

    # Top Metric Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Total Samples (N)", "130", "Patient biopsy specimens")
    with c2:
        render_metric_card("Probe Features (P)", "54,675", "Affymetrix HG-U133_Plus_2")
    with c3:
        render_metric_card("Feature Ratio", "420.6 : 1", "P / N ratio")
    with c4:
        render_metric_card("Tissue Classes", "5", "4 tumors + 1 normal control")
    with c5:
        render_metric_card("Missing Values", "0", "0.00% missing rate")

    st.markdown("### 🔬 Class Composition & Imbalance")
    c_left, c_right = st.columns([1.4, 1])

    class_counts = y.value_counts().reset_index()
    class_counts.columns = ["Tissue Type", "Sample Count"]
    class_counts["Percentage"] = (class_counts["Sample Count"] / len(y) * 100).round(1)
    class_counts["Ratio to Smallest"] = (class_counts["Sample Count"] / class_counts["Sample Count"].min()).round(2)

    with c_left:
        fig_dist = px.bar(
            class_counts,
            x="Tissue Type",
            y="Sample Count",
            color="Tissue Type",
            color_discrete_map=CLASS_COLORS,
            text="Sample Count",
            title="Biopsy Sample Counts Across 5 Brain Tissue Classes"
        )
        fig_dist.update_traces(textposition="outside")
        fig_dist.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=50, b=20),
            yaxis_title="Sample Count",
            showlegend=False
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with c_right:
        st.markdown("##### 📋 Composition Breakdown")
        st.dataframe(
            class_counts.style.format({
                "Percentage": "{:.1f}%",
                "Ratio to Smallest": "{:.2f}x"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.markdown(
            """
            - **Dominant class:** `ependymoma` ($N=46$, 35.4%)
            - **Minority class:** `normal` controls ($N=13$, 10.0%)
            - **Class Imbalance Ratio:** $3.54 : 1$ (Moderate imbalance)
            """
        )

    # Biological and Measurement Distinctions
    st.markdown("### 🧬 Key Biological & Measurement Distinctions")
    col_bio1, col_bio2 = st.columns(2)
    with col_bio1:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #2563EB; margin-top: 0;">Probe Sets vs. Unique Genes</h5>
            <p style="font-size: 0.9rem; color: #334155; margin: 0; line-height: 1.55;">
                The 54,675 features are <b>Affymetrix probe sets</b>, not 54,675 unique individual genes.
                In high-density microarrays, multiple probe sets frequently interrogate alternative splice variants,
                promoters, or non-coding transcripts of the same gene family. Consequently, extensive collinearity exists.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_bio2:
        st.markdown(r"""
        <div class="lab-card">
            <h5 style="color: #0D9488; margin-top: 0;">Expression Measurement Scale</h5>
            <p style="font-size: 0.9rem; color: #334155; margin: 0; line-height: 1.55;">
                Expression measurements represent <b>transformed and normalized hybridization intensities</b>.
                While normalized to stabilize variance, the exact mathematical logarithmic scale ($\log_2$) is unverified
                from raw GEO metadata. Features are mean-centered prior to PCA without artificial variance standardization.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Contextual 'Why?' Explanation
    render_why_card(
        question="Why does PCA reduce dimensions in high-throughput genomics?",
        answer=(
            "When analyzing 54,675 features from 130 samples, 130 observations can mathematically span at most a "
            "129-dimensional linear subspace (rank <= N-1). Thus, 54,546 original coordinate directions represent "
            "empty degrees of freedom. PCA finds the orthogonal axes of maximal variance across all features, "
            "capturing genuine biological coordination while eliminating tens of thousands of redundant dimensions."
        ),
        technical_detail=(
            r"""
            Given centered data matrix $X \in \mathbb{R}^{130 \times 54675}$, the sample covariance matrix is:
            $$\Sigma = \frac{1}{N-1} X^T X \in \mathbb{R}^{54675 \times 54675}$$
            The rank of $\Sigma$ is bounded by:
            $$\operatorname{rank}(\Sigma) \le \min(N-1, P) = \min(129, 54675) = 129$$
            Hence, exactly 129 eigenvalues are strictly non-zero, and at least 54,546 eigenvalues are identically zero.
            """
        )
    )

    # Sample Data Preview Expander
    with st.expander("🔍 Inspect Feature Matrix Preview (First 10 Samples, First 8 Probes)", expanded=False):
        preview_df = pd.concat([y.rename("tissue_type"), X.iloc[:, :8]], axis=1)
        st.dataframe(preview_df.head(10), use_container_width=True)


# =============================================================================
# RESEARCH LAB — 2. PCA PLAYGROUND
# =============================================================================

def render_pca_playground():
    render_header(
        title="PCA Playground",
        subtitle="Interactive component tuning, variance preservation, projections, and reconstruction analysis.",
        badge="Research Lab — Page 2"
    )

    pca_var = results["pca_variance"]
    reconstruction = results["pca_reconstruction"]
    fixed_k = results.get("fixed_k_classification", pd.DataFrame())
    baseline_metrics = results["baseline_metrics"]
    base_a = baseline_metrics[baseline_metrics["model"] == "Baseline A (Original Scale)"]
    base_bal_acc = float(base_a["balanced_accuracy"].mean() * 100)
    base_acc = float(base_a["accuracy"].mean() * 100)
    base_f1 = float(base_a["macro_f1"].mean() * 100)

    st.markdown("### 🎛️ Interactive Component Selection")

    # Quick Selection Buttons
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("📌 Scree Elbow (k = 14)", use_container_width=True):
            st.session_state["k_pca"] = 14
    with btn_col2:
        if st.button("📌 Parallel Analysis (k = 17)", use_container_width=True):
            st.session_state["k_pca"] = 17
    with btn_col3:
        if st.button("📌 95% Cumulative Variance (k = 85)", use_container_width=True):
            st.session_state["k_pca"] = 85

    # Slider for k (1 to 129)
    current_k = int(st.session_state.get("k_pca", 14))
    k = st.slider(
        "Select number of Principal Components (k):",
        min_value=1,
        max_value=129,
        value=current_k,
        key="k_slider"
    )
    st.session_state["k_pca"] = k

    # Derived values from pca_variance.csv
    row_k = pca_var[pca_var["component"] == k].iloc[0]
    cum_var_pct = row_k["cumulative_explained_variance"] * 100
    indiv_var_pct = row_k["explained_variance_ratio"] * 100
    dim_reduction_pct = (1.0 - (k / 54675.0)) * 100

    # Reconstruction MSE lookup (strict: only measured counts)
    rec_match = reconstruction[reconstruction["n_components"] == k]
    if len(rec_match) > 0:
        rec_mse_str = f"{rec_match.iloc[0]['reconstruction_mse']:.4f}"
        rec_sub = "In-sample exploratory MSE (Phase 4)"
    else:
        rec_mse_str = "Not evaluated"
        rec_sub = "Evaluated at k ∈ {2, 5, 10, 20, 30, 50, 75, 100, 129}"

    # Derived values from fixed_k_classification_metrics.csv (leak-free 5-fold cross-validation)
    has_cv_metrics = (k <= 103 and not fixed_k.empty and (fixed_k["k"] == k).any())
    if has_cv_metrics:
        row_cv = fixed_k[fixed_k["k"] == k].iloc[0]
        cv_bal_acc = float(row_cv["balanced_accuracy_mean"] * 100)
        cv_bal_acc_sd = float(row_cv["balanced_accuracy_std"] * 100)
        cv_acc = float(row_cv["accuracy_mean"] * 100)
        cv_acc_sd = float(row_cv["accuracy_std"] * 100)
        cv_f1 = float(row_cv["macro_f1_mean"] * 100)
        cv_f1_sd = float(row_cv["macro_f1_std"] * 100)
        cv_rec_mse = float(row_cv["reconstruction_mse_mean"])
        cv_rec_mse_sd = float(row_cv["reconstruction_mse_std"])

        delta_bal = cv_bal_acc - base_bal_acc
        delta_str = f"{delta_bal:+.2f}% vs Baseline" if abs(delta_bal) >= 0.01 else "Matches Baseline"

        cv_bal_str = f"{cv_bal_acc:.2f}%"
        cv_bal_sub = f"± {cv_bal_acc_sd:.2f}% ({delta_str})"
        cv_acc_str = f"{cv_acc:.2f}%"
        cv_acc_sub = f"± {cv_acc_sd:.2f}% (Baseline: {base_acc:.2f}%)"
        cv_f1_str = f"{cv_f1:.2f}%"
        cv_f1_sub = f"± {cv_f1_sd:.2f}% (Baseline: {base_f1:.2f}%)"
        cv_rec_str = f"{cv_rec_mse:.4f}"
        cv_rec_sub = f"± {cv_rec_mse_sd:.4f} (Validation folds)"
    else:
        cv_bal_str = "N/A"
        cv_bal_sub = "Exceeds CV rank limit (k > 103)"
        cv_acc_str = "N/A"
        cv_acc_sub = "Exceeds CV rank limit (k > 103)"
        cv_f1_str = "N/A"
        cv_f1_sub = "Exceeds CV rank limit (k > 103)"
        cv_rec_str = "N/A"
        cv_rec_sub = "Exceeds CV rank limit (k > 103)"

    # Metric Cards — Two distinct levels: Exploratory Variance vs. Cross-Validation Classification
    st.markdown("##### 🌐 1. Full-Cohort Exploratory PCA (Unsupervised, N = 130)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Retained Components (k)", f"{k} / 129", f"{k/54675*100:.3f}% of raw features")
    with c2:
        render_metric_card("Cumulative Variance", f"{cum_var_pct:.2f}%", f"Captured across all 54,675 probes")
    with c3:
        render_metric_card("Input Dimension Reduction", f"{dim_reduction_pct:.2f}%", f"54,675 → {k} components")
    with c4:
        render_metric_card("In-Sample Recon MSE", rec_mse_str, rec_sub)

    st.markdown("##### 🎯 2. Cross-Validated Classification Performance (Leak-Free 5-Fold CV)")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        render_metric_card("Balanced Accuracy (CV)", cv_bal_str, cv_bal_sub)
    with q2:
        render_metric_card("Overall Accuracy (CV)", cv_acc_str, cv_acc_sub)
    with q3:
        render_metric_card("Macro F1-Score (CV)", cv_f1_str, cv_f1_sub)
    with q4:
        render_metric_card("Held-Out Recon MSE", cv_rec_str, cv_rec_sub)

    if k > 103:
        st.info(
            f"ℹ️ **Cross-Validation Rank Ceiling Reached (k = {k} > 103):** "
            "Cross-validated classification results are only mathematically defined up to **k = 103**. "
            "In 5-fold cross-validation with N = 130 total samples, each training fold contains $N_{\\text{train}} = 104$ samples. "
            "Centering the training data subtracts one degree of freedom, restricting the maximum mathematical rank to $104 - 1 = 103$. "
            "Because PCA is fit strictly on the training fold to prevent data leakage, training-fold PCA cannot produce more than 103 components. "
            "Component counts from $k = 104$ to $129$ represent exploratory unsupervised variance across the entire 130-sample cohort."
        )

    # Dynamic Interpretation derived from actual CSVs
    special_notes = []
    if k == 14:
        special_notes.append("This is the component count selected by the Scree Elbow criterion on the full dataset.")
    elif k == 17:
        special_notes.append("This is the component count selected by Horn's Parallel Analysis on the full dataset.")
    elif k == 85:
        special_notes.append("This is the component count selected by the 95% cumulative variance criterion on the full dataset.")

    special_txt = f" **{' '.join(special_notes)}**" if special_notes else ""
    if has_cv_metrics:
        perf_txt = f" In 5-fold cross-validation, this {k}-component representation achieves <b>{cv_bal_acc:.2f}%</b> balanced accuracy ({delta_str}) and <b>{cv_acc:.2f}%</b> overall accuracy."
    else:
        perf_txt = f" Downstream classification performance cannot be evaluated for k = {k} because training folds in 5-fold cross-validation have a maximum rank ceiling of 103."

    st.markdown(f"""
    <div class="lab-card" style="border-left: 4px solid #2563EB; margin-top: 0.5rem;">
        <b>Dynamic Interpretation:</b> With <b>{k}</b> principal components, approximately <b>{cum_var_pct:.2f}%</b>
        of the full dataset's variance is retained (a <b>{dim_reduction_pct:.2f}%</b> reduction in input dimensions).{perf_txt}{special_txt}
        <br><span style="font-size: 0.82rem; color: #64748B;">
        Note: Retained variance measures total gene expression signal preservation; classification accuracy measures out-of-fold diagnostic discrimination between tissue categories.
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Main Visualizations Tabs
    tab_clf, tab_var, tab_proj, tab_rec = st.tabs([
        "🎯 Classification Performance vs. Components (k = 1 to 103)",
        "📉 Variance Spectrum & Scree Plot",
        "🔮 Interactive Projections (2D & 3D)",
        "📐 Reconstruction Error (In-Sample vs. Held-Out)"
    ])

    with tab_clf:
        st.markdown("#### 🎯 Cross-Validated Classification Performance Across Fixed Component Counts ($k = 1$ to $103$)")
        st.caption("Each point represents the empirical mean across 5 stratified validation folds (515 total leakage-free logistic regression fits).")

        if not fixed_k.empty:
            fig_perf = go.Figure()

            # Shaded ±1 SD band for Balanced Accuracy
            bal_upper = (fixed_k["balanced_accuracy_mean"] + fixed_k["balanced_accuracy_std"]) * 100
            bal_lower = (fixed_k["balanced_accuracy_mean"] - fixed_k["balanced_accuracy_std"]) * 100

            fig_perf.add_trace(go.Scatter(
                x=pd.concat([fixed_k["k"], fixed_k["k"][::-1]]),
                y=pd.concat([bal_upper, bal_lower[::-1]]),
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=True,
                name="±1 SD Band (Balanced Acc)"
            ))

            # Balanced Accuracy line
            fig_perf.add_trace(go.Scatter(
                x=fixed_k["k"],
                y=fixed_k["balanced_accuracy_mean"] * 100,
                name="Balanced Accuracy (%)",
                mode="lines+markers",
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=4),
                hovertemplate="k=%{x}<br>Balanced Acc: %{y:.2f}%<extra></extra>"
            ))

            # Overall Accuracy line
            fig_perf.add_trace(go.Scatter(
                x=fixed_k["k"],
                y=fixed_k["accuracy_mean"] * 100,
                name="Overall Accuracy (%)",
                mode="lines",
                line=dict(color="#8B5CF6", width=2, dash="dash"),
                hovertemplate="k=%{x}<br>Overall Acc: %{y:.2f}%<extra></extra>"
            ))

            # Macro F1-Score line
            fig_perf.add_trace(go.Scatter(
                x=fixed_k["k"],
                y=fixed_k["macro_f1_mean"] * 100,
                name="Macro F1-Score (%)",
                mode="lines",
                line=dict(color="#0D9488", width=2, dash="dot"),
                hovertemplate="k=%{x}<br>Macro F1: %{y:.2f}%<extra></extra>"
            ))

            # All-Features Baseline horizontal reference line
            fig_perf.add_hline(
                y=base_bal_acc,
                line_dash="dashdot",
                line_color="#0F172A",
                line_width=2,
                annotation_text=f"All-Features Baseline ({base_bal_acc:.2f}%)",
                annotation_position="bottom right"
            )

            # Selected k marker (if k <= 103)
            if k <= 103:
                sel_row = fixed_k[fixed_k["k"] == k].iloc[0]
                sel_bal = float(sel_row["balanced_accuracy_mean"] * 100)
                fig_perf.add_vline(
                    x=k,
                    line_dash="dash",
                    line_color="#EF4444",
                    line_width=2,
                    annotation_text=f"Selected k={k} ({sel_bal:.2f}%)",
                    annotation_position="top left"
                )
                fig_perf.add_trace(go.Scatter(
                    x=[k],
                    y=[sel_bal],
                    mode="markers",
                    name=f"Selected k={k}",
                    marker=dict(size=12, color="#EF4444", symbol="circle", line=dict(color="#FFFFFF", width=2)),
                    hoverinfo="skip"
                ))
            else:
                fig_perf.add_annotation(
                    text=f"Selected k={k} exceeds the 5-fold cross-validation rank ceiling (103)",
                    xref="paper", yref="paper",
                    x=0.5, y=0.95, showarrow=False,
                    font=dict(size=12, color="#EF4444")
                )

            # Milestone vertical reference lines
            fig_perf.add_vline(x=14, line_dash="dot", line_color="#F59E0B", annotation_text="Elbow (14)", annotation_position="bottom left")
            fig_perf.add_vline(x=17, line_dash="dot", line_color="#0D9488", annotation_text="PA (17)", annotation_position="bottom right")
            fig_perf.add_vline(x=70, line_dash="dot", line_color="#EC4899", annotation_text="Parity (70)", annotation_position="top left")

            fig_perf.update_layout(
                height=450,
                margin=dict(l=20, r=20, t=50, b=20),
                xaxis=dict(title="Number of Principal Components (k)", range=[1, 105], dtick=10),
                yaxis=dict(title="Cross-Validation Performance (%)", range=[15, 105]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_perf, use_container_width=True)

            # Performance Milestones Callout
            st.markdown("""
            <div style="font-size: 0.85rem; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.75rem; margin-top: 0.5rem;">
                <b>Key Performance Transitions:</b>
                <ul style="margin: 0.25rem 0 0 1.25rem; padding: 0;">
                    <li><b>k = 1:</b> Poor performance (21.05% balanced accuracy) because a 1D line cannot separate 5 tissue classes.</li>
                    <li><b>k = 5:</b> Rapid ascent to <b>86.73%</b> balanced accuracy — first 5 PCs capture primary inter-class boundaries.</li>
                    <li><b>k = 14 (Elbow):</b> Achieves <b>91.23%</b> balanced accuracy (a 99.97% dimensionality reduction).</li>
                    <li><b>k = 17 (Parallel Analysis):</b> Achieves <b>92.21%</b> balanced accuracy with just 17 components.</li>
                    <li><b>k ≥ 70:</b> Reaches <b>96.65%</b> balanced accuracy, achieving 100% parity with the 54,675 all-features baseline.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with tab_var:
        fig_scree = go.Figure()
        # Individual variance bars
        fig_scree.add_trace(go.Bar(
            x=pca_var["component"],
            y=pca_var["explained_variance_ratio"] * 100,
            name="Individual Variance (%)",
            marker_color="#CBD5E1",
            opacity=0.7
        ))
        # Cumulative variance line
        fig_scree.add_trace(go.Scatter(
            x=pca_var["component"],
            y=pca_var["cumulative_explained_variance"] * 100,
            name="Cumulative Variance (%)",
            mode="lines",
            line=dict(color="#2563EB", width=3)
        ))
        # Selected k marker
        fig_scree.add_vline(
            x=k,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=f"Selected k={k} ({cum_var_pct:.1f}%)",
            annotation_position="top right"
        )
        # Reference milestone markers
        milestones = [(5, 50, "50% (PC5)"), (16, 70, "70% (PC16)"), (31, 80, "80% (PC31)"), (60, 90, "90% (PC60)"), (85, 95, "95% (PC85)")]
        for m_pc, m_var, m_lbl in milestones:
            fig_scree.add_annotation(
                x=m_pc, y=m_var,
                text=m_lbl,
                showarrow=True, arrowhead=1, arrowsize=1,
                font=dict(size=10, color="#64748B")
            )

        fig_scree.update_layout(
            title="Principal Component Variance Spectrum & Cumulative Concentration",
            xaxis_title="Principal Component Rank (1 to 129)",
            yaxis_title="Explained Variance Percentage (%)",
            height=420,
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_scree, use_container_width=True)

    with tab_proj:
        pca_df = compute_pca_scores_cached()
        proj_mode = st.radio("Projection Format:", ["2D Scatter Plot", "3D Interactive Scatter Plot"], horizontal=True)

        col_px, col_py, col_pz = st.columns(3)
        with col_px:
            pc_x = st.selectbox("X-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=0)
        with col_py:
            pc_y = st.selectbox("Y-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=1)

        if proj_mode == "2D Scatter Plot":
            fig_2d = px.scatter(
                pca_df,
                x=pc_x,
                y=pc_y,
                color="type",
                color_discrete_map=CLASS_COLORS,
                hover_name=pca_df.index,
                title=f"2D Unsupervised PCA Projection: {pc_x} vs. {pc_y}"
            )
            fig_2d.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=0.5, color="#1E293B")))
            fig_2d.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_2d, use_container_width=True)
        else:
            with col_pz:
                pc_z = st.selectbox("Z-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=2)
            fig_3d = px.scatter_3d(
                pca_df,
                x=pc_x,
                y=pc_y,
                z=pc_z,
                color="type",
                color_discrete_map=CLASS_COLORS,
                hover_name=pca_df.index,
                title=f"3D PCA Projection: {pc_x}, {pc_y}, {pc_z}"
            )
            fig_3d.update_traces(marker=dict(size=5, opacity=0.85))
            fig_3d.update_layout(height=520, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_3d, use_container_width=True)

    with tab_rec:
        st.markdown("#### 📐 Reconstruction Error: In-Sample Fit vs. Held-Out Generalization")
        fig_rec = go.Figure()

        # In-sample exploratory MSE from Phase 4
        fig_rec.add_trace(go.Scatter(
            x=reconstruction["n_components"],
            y=reconstruction["reconstruction_mse"],
            mode="lines+markers",
            name="In-Sample Exploratory MSE (Phase 4)",
            line=dict(color="#EF4444", width=2.5),
            marker=dict(size=7, color="#B91C1C")
        ))

        # Held-out validation MSE from Phase 8
        if not fixed_k.empty:
            fig_rec.add_trace(go.Scatter(
                x=fixed_k["k"],
                y=fixed_k["reconstruction_mse_mean"],
                mode="lines",
                name="Held-Out Validation MSE (5-Fold CV Mean)",
                line=dict(color="#2563EB", width=2, dash="dash")
            ))

        fig_rec.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(title="Number of Components (k)", range=[1, 131]),
            yaxis=dict(title="Reconstruction Mean Squared Error (MSE)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_rec, use_container_width=True)
        st.caption(
            "Methodological Note: Red curve represents full-dataset in-sample exploratory reconstruction from Phase 4 (evaluated at 9 selected component counts). "
            "Blue dashed curve represents out-of-fold validation reconstruction MSE measured across 5 cross-validation folds from Phase 8."
        )

    # Side-by-Side Comparison Container
    st.markdown("### ⚖️ Side-by-Side Component Comparison")
    st.write("Compare two component configurations across full-data variance and cross-validated classification performance:")
    c_cmp1, c_cmp2 = st.columns(2)
    with c_cmp1:
        k_a = st.selectbox("Configuration A (k_A):", options=list(range(1, 130)), index=13)  # default 14
    with c_cmp2:
        k_b = st.selectbox("Configuration B (k_B):", options=list(range(1, 130)), index=84)  # default 85

    row_a = pca_var[pca_var["component"] == k_a].iloc[0]
    row_b = pca_var[pca_var["component"] == k_b].iloc[0]

    var_a = row_a["cumulative_explained_variance"] * 100
    var_b = row_b["cumulative_explained_variance"] * 100
    red_a = (1.0 - (k_a / 54675.0)) * 100
    red_b = (1.0 - (k_b / 54675.0)) * 100
    delta_var = var_b - var_a

    if not fixed_k.empty:
        match_a = fixed_k[fixed_k["k"] == k_a]
        bal_a_str = f"{match_a.iloc[0]['balanced_accuracy_mean']*100:.2f}% (±{match_a.iloc[0]['balanced_accuracy_std']*100:.2f}%)" if len(match_a) > 0 else "N/A (k > 103)"
        mse_a_str = f"{match_a.iloc[0]['reconstruction_mse_mean']:.4f}" if len(match_a) > 0 else "N/A (k > 103)"

        match_b = fixed_k[fixed_k["k"] == k_b]
        bal_b_str = f"{match_b.iloc[0]['balanced_accuracy_mean']*100:.2f}% (±{match_b.iloc[0]['balanced_accuracy_std']*100:.2f}%)" if len(match_b) > 0 else "N/A (k > 103)"
        mse_b_str = f"{match_b.iloc[0]['reconstruction_mse_mean']:.4f}" if len(match_b) > 0 else "N/A (k > 103)"
    else:
        bal_a_str, bal_b_str = "-", "-"
        mse_a_str, mse_b_str = "-", "-"

    cmp_df = pd.DataFrame({
        "Metric": [
            "Retained Components (k)",
            "Cumulative Variance Retained (Full Cohort)",
            "Input Dimension Reduction",
            "Cross-Validated Balanced Accuracy (5-Fold Mean)",
            "Held-Out Validation Reconstruction MSE",
            "Variance Difference (B - A)"
        ],
        f"Configuration A (k={k_a})": [
            f"{k_a}",
            f"{var_a:.2f}%",
            f"{red_a:.2f}%",
            bal_a_str,
            mse_a_str,
            "-"
        ],
        f"Configuration B (k={k_b})": [
            f"{k_b}",
            f"{var_b:.2f}%",
            f"{red_b:.2f}%",
            bal_b_str,
            mse_b_str,
            f"{delta_var:+.2f}%"
        ]
    })
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    st.caption("Note: Cross-validated classification metrics and held-out reconstruction MSE are evaluated for all k ∈ [1, 103]. For k > 103, classification is mathematically undefined in 5-fold CV due to the 103-rank ceiling.")

    # Contextual 'Why?' Cards
    render_why_card(
        question="Why do different component retention methods select different numbers of components?",
        answer=(
            "Each criterion answers a distinct question: Scree Elbow (k=14) locates the point of maximum geometric curvature "
            "where marginal variance drops sharply; Parallel Analysis (k=17) identifies components that exceed randomized "
            "noise eigenvalues; and 95% Variance (k=85) ensures conservative linear signal preservation across all features."
        )
    )
    render_why_card(
        question="Why doesn't higher explained variance guarantee higher classification accuracy?",
        answer=(
            "PCA is an unsupervised technique that maximizes total dataset variance across all features without knowing "
            "class labels. Some high-variance components capture non-disease technical variation, while lower-variance "
            "components may contain critical diagnostic boundaries. Hence, variance preservation does not automatically equal classification fidelity."
        )
    )


# =============================================================================
# RESEARCH LAB — 3. CLASSIFICATION RESULTS
# =============================================================================

def render_classification_results():
    render_header(
        title="Classification Results",
        subtitle="Cross-validated logistic regression performance across raw features and PCA subspaces.",
        badge="Research Lab — Page 3"
    )

    clf_metrics = results["pca_classification_metrics"]
    baseline_metrics = results["baseline_metrics"]
    preds_df = results["pca_classification_predictions"]

    # Compute exact means and standard deviations from CSVs
    base_sub = baseline_metrics[baseline_metrics["model"] == "Baseline A (Original Scale)"]
    b_acc_mean = base_sub["accuracy"].mean()
    b_acc_std = base_sub["accuracy"].std()
    b_bal_mean = base_sub["balanced_accuracy"].mean()
    b_bal_std = base_sub["balanced_accuracy"].std()
    b_f1_mean = base_sub["macro_f1"].mean()
    b_f1_std = base_sub["macro_f1"].std()

    grouped_clf = clf_metrics.groupby("method").agg({
        "accuracy": ["mean", "std"],
        "balanced_accuracy": ["mean", "std"],
        "macro_f1": ["mean", "std"],
        "n_components": "mean"
    }).reset_index()
    grouped_clf.columns = ["method", "acc_mean", "acc_std", "bal_mean", "bal_std", "f1_mean", "f1_std", "n_components_mean"]

    # Key Finding Box
    st.markdown("""
    <div class="lab-card" style="border-left: 4px solid #2563EB;">
        <h4 style="color: #1E40AF; margin-top: 0; margin-bottom: 0.35rem; font-size: 1.05rem;">
            🏆 Core Finding: Zero Classification Prediction Degradation with >99.8% Feature Reduction
        </h4>
        <p style="margin: 0; color: #1E3A8A; font-size: 0.92rem; line-height: 1.55;">
            The <b>95% variance PCA model</b> matched the baseline's out-of-fold predictions in the evaluated five-fold
            cross-validation experiment (<b>126 / 130 correct</b>, identical balanced accuracy of <b>96.65%</b>),
            while using approximately <b>69 components</b> per training fold instead of 54,675 input features.
        </p>
        <div style="font-size: 0.8rem; color: #64748B; margin-top: 0.4rem;">
            Scientific Caution: This indicates linear signal preservation within this evaluated 130-sample cohort. It does not imply global optimality, perfect accuracy, or proven multi-center clinical readiness.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Component Count Clarification Card
    st.markdown("""
    <div class="lab-card">
        <h5 style="color: #0F172A; margin-top: 0; margin-bottom: 0.3rem;">📌 Component Count Distinction: Full-Dataset vs. Training-Fold Mean</h5>
        <div style="font-size: 0.88rem; color: #334155; line-height: 1.5;">
            • <b>PCA 95% Variance:</b> Full-dataset reference selection = <b>85 PCs</b> | Cross-validation fold mean = <b>69.4 PCs</b><br>
            • <b>PCA Parallel Analysis:</b> Full-dataset reference selection = <b>17 PCs</b> | Cross-validation fold mean = <b>14.4 PCs</b><br>
            • <b>PCA Scree Elbow:</b> Full-dataset reference selection = <b>14 PCs</b> | Cross-validation fold mean = <b>13.6 PCs</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Metric Selection and Plotly Comparison Bar Chart
    c_sel, c_plot = st.columns([1, 2.2])

    with c_sel:
        metric_choice = st.selectbox(
            "Select Evaluation Metric:",
            ["Balanced Accuracy (Primary)", "Macro F1-Score", "Overall Accuracy"]
        )

        metric_map = {
            "Balanced Accuracy (Primary)": ("bal_mean", "bal_std", b_bal_mean, b_bal_std, "Balanced Accuracy"),
            "Macro F1-Score": ("f1_mean", "f1_std", b_f1_mean, b_f1_std, "Macro F1"),
            "Overall Accuracy": ("acc_mean", "acc_std", b_acc_mean, b_acc_std, "Overall Accuracy")
        }
        col_m, col_s, b_m, b_s, metric_label = metric_map[metric_choice]

        chart_rows = [
            {"Model": "All-Features Baseline", "Fold Mean": b_m * 100, "Fold SD": b_s * 100, "Mean Dims": "54,675"}
        ]
        for _, r in grouped_clf.iterrows():
            chart_rows.append({
                "Model": r["method"],
                "Fold Mean": r[col_m] * 100,
                "Fold SD": r[col_s] * 100,
                "Mean Dims": f"{r['n_components_mean']:.1f}"
            })
        chart_df = pd.DataFrame(chart_rows)

        st.markdown("##### 📊 Model Summary Table")
        display_tbl = chart_df.copy()
        display_tbl["Fold Mean ± SD"] = display_tbl.apply(lambda row: f"{row['Fold Mean']:.2f}% ± {row['Fold SD']:.2f}%", axis=1)
        st.dataframe(display_tbl[["Model", "Mean Dims", "Fold Mean ± SD"]], use_container_width=True, hide_index=True)

    with c_plot:
        fig_bars = go.Figure()
        fig_bars.add_trace(go.Bar(
            x=chart_df["Model"],
            y=chart_df["Fold Mean"],
            error_y=dict(type="data", array=chart_df["Fold SD"], visible=True),
            marker_color=["#0F172A", "#2563EB", "#0D9488", "#F59E0B"],
            text=[f"{m:.2f}%" for m in chart_df["Fold Mean"]],
            textposition="outside"
        ))
        fig_bars.update_layout(
            title=f"5-Fold Cross-Validation: {metric_label} (Mean ± Sample SD across Folds)",
            yaxis_title=f"{metric_label} (%)",
            yaxis_range=[80, 105],
            height=380,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_bars, use_container_width=True)

    # Interactive Confusion Matrix
    st.markdown("### 🔍 Out-of-Fold Confusion Matrix & Error Breakdown")
    c_cm_ctrl, c_cm_view = st.columns([1, 1.4])

    with c_cm_ctrl:
        cm_model_choice = st.selectbox(
            "Select Model for Confusion Matrix:",
            [
                "PCA 95% Variance (Fold Mean k=69.4)",
                "PCA Parallel Analysis (Fold Mean k=14.4)",
                "PCA Scree Elbow (Fold Mean k=13.6)"
            ]
        )
        norm_toggle = st.checkbox("Normalize by true class (Recall)", value=False)

        pred_map = {
            "PCA 95% Variance (Fold Mean k=69.4)": "pred_pca_95_variance",
            "PCA Parallel Analysis (Fold Mean k=14.4)": "pred_pca_parallel_analysis",
            "PCA Scree Elbow (Fold Mean k=13.6)": "pred_pca_scree_elbow"
        }
        pred_col = pred_map[cm_model_choice]

        total_samples = len(preds_df)
        correct_samples = (preds_df["true_label"] == preds_df[pred_col]).sum()
        error_samples = total_samples - correct_samples

        st.metric("Correct Predictions", f"{correct_samples} / {total_samples}", f"{(correct_samples/total_samples)*100:.2f}% Overall Accuracy")
        st.metric("Misclassified Samples", f"{error_samples} / {total_samples}", f"-{(error_samples/total_samples)*100:.2f}% Error Rate")

    with c_cm_view:
        labels = sorted(preds_df["true_label"].unique())
        cm = confusion_matrix(preds_df["true_label"], preds_df[pred_col], labels=labels)
        
        if norm_toggle:
            cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            text_format = ".2f"
            color_scale = "Blues"
        else:
            cm_display = cm
            text_format = "d"
            color_scale = "Blues"

        fig_cm = px.imshow(
            cm_display,
            x=labels,
            y=labels,
            text_auto=text_format,
            color_continuous_scale=color_scale,
            title=f"Out-of-Fold Predictions: {cm_model_choice}"
        )
        fig_cm.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="True Class",
            height=380,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    # Advanced Diagnostics Expanders
    with st.expander("🛠️ Advanced Diagnostics: Per-Fold Records & Misclassification List", expanded=False):
        c_diag1, c_diag2 = st.columns(2)
        with c_diag1:
            st.markdown("##### 📋 Per-Fold Metric Records")
            st.dataframe(clf_metrics[["method", "fold", "accuracy", "balanced_accuracy", "macro_f1", "n_components"]], use_container_width=True)
        with c_diag2:
            st.markdown("##### ⚠️ Misclassified Samples for Selected Model")
            err_df = preds_df[preds_df["true_label"] != preds_df[pred_col]]
            st.dataframe(err_df[["sample", "fold", "true_label", pred_col]].rename(columns={pred_col: "predicted"}), use_container_width=True)

    with st.expander("🔬 Convergence Sensitivity Check (max_iter=2000)", expanded=False):
        conv_df = results["pca_convergence_sensitivity"]
        st.dataframe(conv_df[["method", "fold", "converged", "iterations_reached", "balanced_accuracy", "macro_f1"]], use_container_width=True)
        st.caption("Verification: 10/10 folds converged cleanly with zero prediction drift between max_iter=500 and max_iter=2000.")

    # Contextual 'Why?' Cards
    render_why_card(
        question="Why is balanced accuracy our primary evaluation metric?",
        answer=(
            "Because the 5 classes have a 3.54:1 imbalance (46 ependymoma vs 13 normal controls), standard overall accuracy "
            "can be inflated by strong performance on the dominant class alone. Balanced accuracy calculates the unweighted "
            "mean of recall across each class, ensuring equal evaluation weight regardless of cohort frequency."
        )
    )
    render_why_card(
        question="Why must PCA be fitted strictly inside each training fold?",
        answer=(
            "If PCA is fitted on all 130 samples before cross-validation, the principal component axes would incorporate "
            "variance information from held-out validation samples. This causes data leakage, yielding artificially optimistic "
            "validation accuracy that fails to generalize to genuinely unseen clinical data."
        )
    )


# =============================================================================
# RESEARCH EXPLAINED — 1. RESEARCH PROBLEM
# =============================================================================

def render_research_problem():
    render_header(
        title="Research Problem",
        subtitle="Why high-dimensional biomedical data challenges traditional machine learning.",
        badge="Research Explained — Page 1"
    )

    st.markdown("### 🧬 What is Biomedical Expression Data?")
    st.write(
        """
        In functional genomics and oncology, high-throughput microarrays quantify the transcriptional activity of tens of
        thousands of RNA transcripts simultaneously. Each feature corresponds to a specific probe set designed to hybridize
        with mRNA fragments from patient tissue biopsies.
        """
    )

    st.markdown("### ⚠️ The Curse of Dimensionality: P >> N")
    st.write(
        """
        Traditional machine learning algorithms assume that the number of training samples ($N$) exceeds the number of
        features ($P$). However, in biomedical genomics, acquiring patient tissue biopsies is ethically and logistically
        constrained ($N=130$), while microarray platforms measure $P=54,675$ probe sets simultaneously.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #EF4444; margin-top: 0;">Challenges of P >> N</h5>
            <ul style="font-size: 0.89rem; color: #334155; line-height: 1.6; padding-left: 1.2rem; margin: 0;">
                <li><b>Extreme Geometric Sparsity:</b> 130 points in 54,675-dimensional space are isolated at great distances.</li>
                <li><b>High Risk of Overfitting:</b> Classifiers can find spurious chance correlations that fail on new data.</li>
                <li><b>Collinear Redundancy:</b> Genes operate in co-regulated transcriptional networks, creating heavy correlation.</li>
                <li><b>Singular Covariance:</b> Covariance matrices are mathematically rank-deficient and cannot be inverted.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #2563EB; margin-top: 0;">Why Dimensionality Reduction?</h5>
            <ul style="font-size: 0.89rem; color: #334155; line-height: 1.6; padding-left: 1.2rem; margin: 0;">
                <li><b>Feature Compression:</b> Shrinks storage and computation by over 99.8%.</li>
                <li><b>Noise Suppression:</b> Separates structured biological variance from stochastic hybridization noise.</li>
                <li><b>Overfitting Mitigation:</b> Reduces free parameters in downstream classifiers.</li>
                <li><b>Scientific Visualization:</b> Enables 2D and 3D visual exploration of patient tissue relationships.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🎯 Project Research Objective")
    st.info(
        "**Core Research Question:** Can unsupervised Principal Component Analysis compress 54,675 genomic features into "
        "a compact subspace (<100 components) while preserving the linear diagnostic classification signals needed to "
        "distinguish 5 distinct brain tissue categories?"
    )

    with st.expander("🔬 Technical Mathematical Formulation: Rank Constraint & SVD", expanded=False):
        st.markdown(r"""
        Let centered data matrix $X \in \mathbb{R}^{N \times P}$ with $N=130$ and $P=54,675$.
        Via Singular Value Decomposition (SVD):
        $$X = U \Sigma V^T$$
        where $U \in \mathbb{R}^{N \times N}$ and $V \in \mathbb{R}^{P \times P}$ are orthogonal matrices, and $\Sigma \in \mathbb{R}^{N \times P}$ is diagonal.
        
        Because $N < P$, the maximum number of non-zero singular values is:
        $$r = \operatorname{rank}(X) \le \min(N-1, P) = 129$$
        
        Consequently, 54,546 mathematical directions in feature space have identically zero variance. PCA extracts the leading $k \le 129$ columns of $V$ corresponding to the largest singular values, projecting $X$ into:
        $$Z = X V_k \in \mathbb{R}^{N \times k}$$
        """)


# =============================================================================
# RESEARCH EXPLAINED — 2. DATASET & METHODOLOGY
# =============================================================================

def render_dataset_methodology():
    render_header(
        title="Dataset & Methodology",
        subtitle="The leak-free cross-validated machine learning pipeline.",
        badge="Research Explained — Page 2"
    )

    st.markdown("### 🗺️ Complete Research Pipeline")
    st.markdown("""
    ```
    Brain GSE50161 (130 samples × 54,675 probes)
      │
      ├── 1. Data Ingestion & Quality Checks (Missingness = 0, Constant probes = 0)
      │
      ├── 2. Preprocessing: Sample Mean-Centering (Preserves raw relative probe variances)
      │
      ├── 3. Baseline Experiment: 5-Fold Stratified CV on All 54,675 Features
      │
      ├── 4. Unsupervised PCA Exploration: 129-Component Spectrum & In-Sample Reconstruction MSE
      │
      ├── 5. Component Retention Criteria: 95% Variance (k=85), Parallel Analysis (k=17), Scree Elbow (k=14)
      │
      ├── 6. Held-Out Classification Benchmark: Leak-Free 5-Fold Stratified CV Logistic Regression
      │
      └── 7. Intrinsic Dimensionality: TwoNN, Levina-Bickel MLE, and Participation Ratio
    ```
    """)

    st.markdown("### 🛡️ Preventing Data Leakage in Cross-Validation")
    st.write(
        """
        A critical requirement in biomedical machine learning is the strict prevention of data leakage.
        In Phase 6, PCA was **fitted exclusively on the training folds** of each cross-validation split:
        """
    )

    leak_col1, leak_col2 = st.columns(2)
    with leak_col1:
        st.markdown("""
        <div class="lab-card" style="border-left: 4px solid #10B981;">
            <h5 style="color: #065F46; margin-top: 0;">Correct: Leak-Free Cross-Validation</h5>
            <p style="font-size: 0.88rem; color: #334155; line-height: 1.5; margin: 0;">
                1. Split 130 samples into 5 stratified training and validation folds.<br>
                2. Fit PCA on training fold (e.g. 104 samples).<br>
                3. Determine component cutoff $k$ on training fold.<br>
                4. Project validation fold (26 samples) using training eigenvectors.<br>
                5. Train logistic regression on training projections; evaluate on validation projections.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with leak_col2:
        st.markdown("""
        <div class="lab-card" style="border-left: 4px solid #EF4444;">
            <h5 style="color: #991B1B; margin-top: 0;">Flawed: Pre-Transform Leakage</h5>
            <p style="font-size: 0.88rem; color: #334155; line-height: 1.5; margin: 0;">
                Fitting PCA on all 130 samples before cross-validation allows held-out validation samples
                to influence the principal axes. This inflates reported accuracy, masking overfitting and failing
                in actual clinical deployments.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📐 Evaluation Metrics Formulation")
    with st.expander("View Mathematical Metric Definitions", expanded=False):
        st.markdown(r"""
        For a multiclass problem with classes $c \in \{1, \dots, C\}$:
        
        1. **Balanced Accuracy:** Unweighted mean of recall across all classes:
        $$\text{Balanced Accuracy} = \frac{1}{C} \sum_{c=1}^C \frac{TP_c}{TP_c + FN_c}$$
        
        2. **Macro F1-Score:** Unweighted harmonic mean of precision and recall per class:
        $$\text{Macro F1} = \frac{1}{C} \sum_{c=1}^C \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$$
        
        3. **Overall Accuracy:** Total correctly classified samples over total sample count:
        $$\text{Overall Accuracy} = \frac{\sum_{c=1}^C TP_c}{N}$$
        """)


# =============================================================================
# RESEARCH EXPLAINED — 3. UNDERSTANDING GRAPHS
# =============================================================================

def render_understanding_graphs():
    render_header(
        title="Understanding Graphs",
        subtitle="Interactive educational gallery explaining all major experimental plots.",
        badge="Research Explained — Page 3"
    )

    mode = st.radio(
        "Explanation Depth:",
        ["Simple (Intuitive)", "Technical (Methodological)"],
        horizontal=True,
        key="explanation_mode_radio"
    )
    st.session_state["explanation_mode"] = mode

    graph_options = [
        "1. Class Distribution Bar Chart",
        "2. Scree Plot (Individual Variance Spectrum)",
        "3. Cumulative Explained Variance Curve",
        "4. PCA 2D Score Projection",
        "5. In-Sample Reconstruction Error Curve",
        "6. Cross-Validation Classification Benchmark",
        "7. Out-of-Fold Confusion Matrix",
        "8. Intrinsic Dimensionality Estimators"
    ]
    selected_graph = st.selectbox("Select Graph to Explore:", graph_options)

    # 1. Class Distribution
    if "1. Class Distribution" in selected_graph:
        X, y = load_dataset_cached()
        counts = y.value_counts().reset_index()
        counts.columns = ["Tissue Type", "Count"]
        fig = px.bar(counts, x="Tissue Type", y="Count", color="Tissue Type", color_discrete_map=CLASS_COLORS, text="Count")
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="The sample frequency for each of the five brain tissue categories in GSE50161.",
            how_to_read="The horizontal axis lists tissue classes; vertical axis indicates biopsy count. Colors differentiate categories.",
            project_result="Ependymoma is the largest class (46), while normal control tissue is the smallest (13), creating a 3.54:1 ratio.",
            why_it_matters="Identifies class imbalance early, demonstrating why balanced accuracy and stratified cross-validation are essential.",
            technical_note="Without stratified sampling, standard random splits could starve folds of the 13 normal controls, inducing severe estimation variance.",
            mode=mode
        )

    # 2. Scree Plot
    elif "2. Scree Plot" in selected_graph:
        pca_var = results["pca_variance"]
        fig = px.bar(pca_var.head(30), x="component", y=pca_var.head(30)["explained_variance_ratio"] * 100, title="Scree Plot (First 30 Components)")
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Principal Component", yaxis_title="Explained Variance (%)")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="The fraction of total dataset variance explained by each individual principal component, ordered from highest to lowest.",
            how_to_read="Each vertical bar represents one principal component eigenvalue. A steep initial drop followed by a flat 'scree' tail indicates variance concentration.",
            project_result="PC1 explains 26.0% and PC2 explains 11.6%. By PC14, marginal variance drops below 1.2%, forming a distinct elbow.",
            why_it_matters="Helps identify the geometric point of diminishing marginal returns (Scree Elbow method = 14 components).",
            technical_note="Eigenvalues equal the sample variance along each eigenvector: λ_i = Var(z_i). The elbow method identifies maximum distance to the chord connecting PC1 and PC129.",
            mode=mode
        )

    # 3. Cumulative Variance Curve
    elif "3. Cumulative Explained Variance" in selected_graph:
        pca_var = results["pca_variance"]
        fig = px.line(pca_var, x="component", y=pca_var["cumulative_explained_variance"] * 100, title="Cumulative Explained Variance")
        fig.add_hline(y=95, line_dash="dash", line_color="#EF4444", annotation_text="95% Threshold (PC85)")
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Retained Components (k)", yaxis_title="Cumulative Variance (%)")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="The running sum of explained variance as additional principal components are added from 1 to 129.",
            how_to_read="The curve rises monotonically from 26% toward 100%. The red dashed line marks the traditional 95% variance threshold.",
            project_result="50% variance is reached at PC5, 70% at PC16, 80% at PC31, 90% at PC60, and 95% at PC85.",
            why_it_matters="Shows that 85 components preserve 95% of all linear variation in the 54,675-dimensional space.",
            technical_note="Cumulative variance equals sum_{i=1}^k λ_i / sum_{j=1}^P λ_j. The total trace equals the sum of sample variances across all 54,675 centered features.",
            mode=mode
        )

    # 4. PCA 2D Projection
    elif "4. PCA 2D Score Projection" in selected_graph:
        pca_df = compute_pca_scores_cached()
        fig = px.scatter(pca_df, x="PC1", y="PC2", color="type", color_discrete_map=CLASS_COLORS, title="PC1 vs. PC2 Score Projection")
        fig.update_traces(marker=dict(size=8, opacity=0.85))
        fig.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="The 130 patient tissue samples projected onto the first two principal component axes without diagnostic labels.",
            how_to_read="Each dot is a patient sample. Spatial proximity indicates similar global gene expression profiles.",
            project_result="Medulloblastoma and glioblastoma cluster into distinct regions, while ependymoma and pilocytic astrocytoma show partial overlap.",
            why_it_matters="Proves that unsupervised directions of maximal transcriptomic variance naturally align with pathological tissue categories.",
            technical_note="Coordinates are factor scores: z_i1 = x_i^T v_1, z_i2 = x_i^T v_2, where v_1, v_2 are the first two orthonormal eigenvectors of the covariance matrix.",
            mode=mode
        )

    # 5. Reconstruction Error
    elif "5. In-Sample Reconstruction Error" in selected_graph:
        rec = results["pca_reconstruction"]
        fig = px.line(rec, x="n_components", y="reconstruction_mse", markers=True, title="In-Sample Reconstruction MSE")
        fig.update_traces(line_color="#EF4444")
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Components (k)", yaxis_title="Reconstruction MSE")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="The mean squared error between the original 54,675 features and their rank-k low-rank reconstruction on the full dataset.",
            how_to_read="As k increases, error decreases monotonically. Lower values indicate closer approximation of original expression values.",
            project_result="In-sample MSE drops sharply from 0.349 at k=2 to 0.033 at k=75, reaching exactly 0.000 at k=129.",
            why_it_matters="Demonstrates how accurately a compressed subspace reproduces original probe-level measurements.",
            technical_note="Reconstruction error MSE = (1 / (N*P)) ||X - Z_k V_k^T||_F^2 = (1 / P) sum_{i=k+1}^P λ_i. Note this is in-sample exploratory error, not validation loss.",
            mode=mode
        )

    # 6. Classification Benchmark
    elif "6. Cross-Validation Classification Benchmark" in selected_graph:
        clf_metrics = results["pca_classification_metrics"]
        base_sub = results["baseline_metrics"][results["baseline_metrics"]["model"] == "Baseline A (Original Scale)"]
        b_mean = base_sub["balanced_accuracy"].mean() * 100
        b_std = base_sub["balanced_accuracy"].std() * 100

        pca_means = clf_metrics.groupby("method")["balanced_accuracy"].agg(["mean", "std"]) * 100
        models = ["All-Features Baseline", "PCA 95% Variance", "PCA Scree Elbow", "PCA Parallel Analysis"]
        means = [b_mean, pca_means.loc["PCA 95% Variance", "mean"], pca_means.loc["PCA Scree Elbow", "mean"], pca_means.loc["PCA Parallel Analysis", "mean"]]
        stds = [b_std, pca_means.loc["PCA 95% Variance", "std"], pca_means.loc["PCA Scree Elbow", "std"], pca_means.loc["PCA Parallel Analysis", "std"]]

        fig = go.Figure(go.Bar(x=models, y=means, error_y=dict(type="data", array=stds, visible=True), marker_color=["#0F172A", "#2563EB", "#F59E0B", "#0D9488"]))
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), yaxis_range=[80, 105], yaxis_title="Balanced Accuracy (%)")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="Comparison of 5-fold cross-validated balanced accuracy (mean ± sample SD) across baseline and three PCA methods.",
            how_to_read="Bar heights show mean balanced accuracy; black error bars denote ±1 sample standard deviation across cross-validation folds.",
            project_result="Baseline and PCA 95% both achieve 96.65% balanced accuracy. PCA Scree Elbow reaches 92.57% and Parallel Analysis reaches 91.81%.",
            why_it_matters="Demonstrates that reducing features by >99.8% to 85 PCs causes zero prediction degradation in out-of-fold cross-validation.",
            technical_note="Fold sample standard deviation is computed with ddof=1: s = sqrt(sum (x_i - x_bar)^2 / 4). Models were fit using L-BFGS logistic regression.",
            mode=mode
        )

    # 7. Confusion Matrix
    elif "7. Out-of-Fold Confusion Matrix" in selected_graph:
        preds = results["pca_classification_predictions"]
        labels = sorted(preds["true_label"].unique())
        cm = confusion_matrix(preds["true_label"], preds["pred_pca_95_variance"], labels=labels)
        fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues", title="PCA 95% Variance Confusion Matrix (126/130 Correct)")
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Predicted", yaxis_title="True")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="Sample-level breakdown of true versus predicted tissue categories for the PCA 95% model across all 130 held-out samples.",
            how_to_read="Diagonal entries represent correctly classified samples. Off-diagonal numbers represent misclassifications.",
            project_result="126 of 130 samples (96.92%) were classified correctly. Exactly 4 samples were misclassified (identical to the all-features baseline).",
            why_it_matters="Reveals class-specific diagnostic performance and confirms exact prediction parity with the all-features baseline model.",
            technical_note="Off-diagonal misclassifications occur primarily between ependymoma and pilocytic astrocytoma, reflecting known transcriptomic overlap in pediatric gliomas.",
            mode=mode
        )

    # 8. Intrinsic Dimensionality
    else:
        id_df = results["intrinsic_dimensionality"].iloc[:8].copy()
        id_df["display_name"] = id_df["method"] + " [" + id_df["configuration"] + "]"
        id_df["category"] = np.where(id_df.index < 5, "Intrinsic Dimensionality", "PCA Selection Reference")
        fig = px.bar(id_df, x="estimated_dimension", y="display_name", orientation="h", color="category", color_discrete_map={"Intrinsic Dimensionality": "#0D9488", "PCA Selection Reference": "#2563EB"})
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Estimated Dimension (d)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

        render_graph_explanation_card(
            what_it_shows="Estimates of the dataset's intrinsic manifold dimension compared against PCA component retention counts.",
            how_to_read="Horizontal bars show estimated degrees of freedom. Green bars are intrinsic dimensionality estimators; blue bars are PCA references.",
            project_result="Participation Ratio yields 14.54, TwoNN yields 10.91–11.73, and Levina-Bickel MLE yields 8.11–11.72.",
            why_it_matters="Provides geometric evidence that the 54,675 genomic features naturally lie on a low-dimensional biological manifold of ~8–15 dimensions.",
            technical_note="Local arithmetic MLE (11.72) exceeds pooled harmonic MLE (8.11) due to the AM-HM inequality in finite-sample neighborhood density estimation.",
            mode=mode
        )


# =============================================================================
# RESEARCH EXPLAINED — 4. EXPERIMENTS & DISCOVERIES
# =============================================================================

def render_experiments_discoveries():
    render_header(
        title="Experiments & Discoveries",
        subtitle="Detailed empirical findings across Phases 3 through 7.",
        badge="Research Explained — Page 4"
    )

    st.markdown("### 🧪 Summary of Research Experiments")

    t1, t2, t3, t4, t5 = st.tabs([
        "Phase 3: Baseline",
        "Phase 4: PCA Variance",
        "Phase 5: Component Selection",
        "Phase 6: Classification",
        "Phase 7: Intrinsic Dimensionality"
    ])

    with t1:
        st.markdown("#### Phase 3: All-Features Baseline Model")
        st.write(
            """
            In Phase 3, we established the benchmark by training multiclass logistic regression directly on all
            **54,675 raw expression probe sets** across 5-fold stratified cross-validation.
            """
        )
        b_sub = results["baseline_metrics"][results["baseline_metrics"]["model"] == "Baseline A (Original Scale)"]
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Baseline Balanced Accuracy", f"{b_sub['balanced_accuracy'].mean()*100:.2f}%", f"± {b_sub['balanced_accuracy'].std()*100:.2f}% SD")
        with c2:
            render_metric_card("Baseline Overall Accuracy", f"{b_sub['accuracy'].mean()*100:.2f}%", f"126 / 130 correct out-of-fold")
        with c3:
            render_metric_card("Baseline Macro F1", f"{b_sub['macro_f1'].mean()*100:.2f}%", f"± {b_sub['macro_f1'].std()*100:.2f}% SD")

    with t2:
        st.markdown("#### Phase 4: Unsupervised PCA & Reconstruction")
        st.write(
            """
            Phase 4 computed the complete 129-component PCA variance spectrum on centered data.
            Variance is concentrated in leading components:
            - **PC1 & PC2:** 37.6% cumulative variance
            - **PC5:** 50.0% cumulative variance
            - **PC16:** 70.0% cumulative variance
            - **PC31:** 80.0% cumulative variance
            - **PC60:** 90.0% cumulative variance
            - **PC85:** 95.0% cumulative variance
            """
        )

    with t3:
        st.markdown("#### Phase 5: Component Retention Rules")
        comp_sel = results["component_selection"]
        st.dataframe(comp_sel[["method", "n_components", "cumulative_variance", "reduction_percent"]], use_container_width=True, hide_index=True)
        st.write(
            """
            - **Scree Elbow (14 PCs):** Geometric maximum curvature on the scree plot (68.8% variance).
            - **Parallel Analysis (17 PCs):** 95th-percentile permutation threshold against randomized noise (71.4% variance).
            - **95% Cumulative Variance (85 PCs):** Preserves nearly all linear signal across the dataset.
            """
        )

    with t4:
        st.markdown("#### Phase 6: Cross-Validated Classification Benchmark")
        st.write(
            """
            Phase 6 evaluated whether compact PCA subspaces maintain tissue classification accuracy without leakage.
            - **PCA 95% Variance (Fold Mean k=69.4):** Matched baseline identically with **96.65% balanced accuracy** (126/130 correct).
            - **PCA Scree Elbow (Fold Mean k=13.6):** Preserved **92.57% balanced accuracy** (121/130 correct) with 99.97% feature compression.
            - **PCA Parallel Analysis (Fold Mean k=14.4):** Preserved **91.81% balanced accuracy** (121/130 correct) with 99.97% feature compression.
            """
        )

    with t5:
        st.markdown("#### Phase 7: Intrinsic Dimensionality Analysis")
        st.write(
            """
            Independent theoretical estimators were applied to measure the intrinsic geometric degrees of freedom:
            - **Participation Ratio (PR):** 14.54 (spectral dimension)
            - **TwoNN Estimator:** 10.91 (full) | 11.73 (10% trimmed)
            - **Levina-Bickel MLE (Local Mean):** 11.72 at k=10
            - **Levina-Bickel MLE (Pooled/Harmonic):** 8.11 at k=10
            
            **Scientific Interpretation:** These independent estimators converge on an intrinsic dimensionality of **~8 to 15**,
            providing a strong geometric explanation for why 14–17 PCA components already capture the primary diagnostic boundaries.
            However, intrinsic dimensionality does not equal the exact component count required for optimal classification.
            """
        )


# =============================================================================
# RESEARCH EXPLAINED — 5. CONCLUSIONS & LIMITATIONS
# =============================================================================

def render_conclusions_limitations():
    render_header(
        title="Conclusions & Limitations",
        subtitle="Summary of scientific insights, methodology boundaries, and final conclusions.",
        badge="Research Explained — Page 5"
    )

    st.markdown("### 🏆 Core Empirical Discoveries")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #2563EB; margin-top: 0;">1. Extreme Feature Reduction</h5>
            <p style="font-size: 0.89rem; color: #334155; line-height: 1.5; margin: 0;">
                Reducing features from 54,675 down to 85 components (>99.8% compression) caused <b>zero out-of-fold prediction degradation</b> in cross-validation (126/130 correct).
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #0D9488; margin-top: 0;">2. Parsimonious 14–17 PCs</h5>
            <p style="font-size: 0.89rem; color: #334155; line-height: 1.5; margin: 0;">
                Compressing to 14 or 17 components preserved <b>>90.9% balanced accuracy</b> and >93% overall accuracy, capturing primary diagnostic signals.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="lab-card">
            <h5 style="color: #6366F1; margin-top: 0;">3. Geometric Manifold Grounding</h5>
            <p style="font-size: 0.89rem; color: #334155; line-height: 1.5; margin: 0;">
                Theoretical intrinsic dimensionality estimators converged on <b>~8–15 dimensions</b>, explaining why compact PCA performs so effectively.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### ⚠️ Transparent Scientific Limitations")
    lim_col1, lim_col2 = st.columns(2)
    with lim_col1:
        st.markdown("""
        <div class="lab-card" style="border-left: 4px solid #F59E0B;">
            <h5 style="color: #B45309; margin-top: 0;">Cohort & Clinical Scope Limitations</h5>
            <ul style="font-size: 0.88rem; color: #334155; line-height: 1.55; padding-left: 1.2rem; margin: 0;">
                <li><b>Small Sample Size (N=130):</b> While typical for brain tumor biopsies, 130 samples limits statistical power.</li>
                <li><b>Single-Dataset Benchmark:</b> Evaluated on GSE50161 without external multi-center clinical validation cohorts.</li>
                <li><b>No Early-Stage Disease Labels:</b> Biopsies are post-surgical diagnostic specimens, not early-screening markers.</li>
                <li><b>No Clinical Diagnostic Readiness:</b> Models are academic research benchmarks, not approved clinical diagnostics.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with lim_col2:
        st.markdown("""
        <div class="lab-card" style="border-left: 4px solid #2563EB;">
            <h5 style="color: #1D4ED8; margin-top: 0;">Methodological & Algorithmic Boundaries</h5>
            <ul style="font-size: 0.88rem; color: #334155; line-height: 1.55; padding-left: 1.2rem; margin: 0;">
                <li><b>Linear Model Scope:</b> Investigated linear PCA and logistic regression; non-linear manifolds were not tested.</li>
                <li><b>No Causal Biomarker Identification:</b> PCA components are dense linear combinations of 54,675 probes.</li>
                <li><b>Exploratory Reconstruction Error:</b> Phase 4 reconstruction MSE reflects in-sample error, not held-out test error.</li>
                <li><b>Unverified Normalization:</b> Expression values are transformed measurements with unverified log2 scaling.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🎓 Final Research Conclusion")
    st.info(
        "**Conclusion:** This project successfully demonstrates that unsupervised linear dimensionality reduction "
        "can compress 54,675 genomic probe features by over 99.8% into 85 principal components with zero degradation "
        "in cross-validated classification fidelity, and into 14 to 17 components while retaining over 91.8% balanced accuracy. "
        "Independent intrinsic dimensionality estimates of ~8–15 confirm that the high-dimensional data naturally occupies "
        "a compact low-dimensional biological manifold."
    )


# =============================================================================
# MAIN ROUTER
# =============================================================================

def main():
    group = st.session_state["nav_group"]
    if group == "Research Lab":
        page = st.session_state["lab_page"]
        if page == "Dataset Explorer":
            render_dataset_explorer()
        elif page == "PCA Playground":
            render_pca_playground()
        elif page == "Classification Results":
            render_classification_results()
        else:
            render_dataset_explorer()
    else:  # Research Explained
        page = st.session_state["explained_page"]
        if page == "Research Problem":
            render_research_problem()
        elif page == "Dataset & Methodology":
            render_dataset_methodology()
        elif page == "Understanding Graphs":
            render_understanding_graphs()
        elif page == "Experiments & Discoveries":
            render_experiments_discoveries()
        elif page == "Conclusions & Limitations":
            render_conclusions_limitations()
        else:
            render_research_problem()


if __name__ == "__main__":
    main()
