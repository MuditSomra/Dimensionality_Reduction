"""
app.py

Interactive Research Dashboard for:
"Reducing High-Dimensional Biomedical Data for Early Disease Signals"
BTech Academic Project (Phases 1-7)

Built with Streamlit & Plotly.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

# Add dashboard directory to sys.path
dashboard_dir = Path(__file__).resolve().parent
if str(dashboard_dir) not in sys.path:
    sys.path.insert(0, str(dashboard_dir))

from utils import (
    CLASS_COLORS,
    METHOD_COLORS,
    get_project_root,
    load_all_results_data,
    load_dataset_cached,
    compute_pca_scores_cached
)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Biomedical Data Reduction Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean academic styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4b5563;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .callout-box {
        background-color: #f0fdf4;
        border-left: 4px solid #16a34a;
        padding: 0.8rem 1.2rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .warning-box {
        background-color: #fffbeb;
        border-left: 4px solid #d97706;
        padding: 0.8rem 1.2rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Load precomputed experimental results
results = load_all_results_data()

# ---------------------------------------------------------
# Sidebar Navigation & Cohort Profile
# ---------------------------------------------------------
st.sidebar.markdown("## 🧬 Biomedical Data Reduction")
st.sidebar.caption("BTech 3rd-Year Academic Research Project")

pages = [
    "📌 1. Project Overview",
    "📊 2. Data Exploration",
    "📉 3. PCA Analysis",
    "🎯 4. Component Selection",
    "🏆 5. Classification Results",
    "📐 6. Intrinsic Dimensionality",
    "📋 7. Conclusions & Limitations"
]

selected_page = st.sidebar.radio("Navigate Pages", pages, index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Profile")
st.sidebar.markdown("""
- **Dataset:** `Brain GSE50161`
- **Samples ($N$):** 130
- **Features ($P$):** 54,675 probes
- **Tissue Classes:** 5 categories
- **Ratio ($P/N$):** 420.6 : 1
- **Max PCA Rank:** 129
""")

st.sidebar.markdown("---")
st.sidebar.caption("Unsupervised Learning & Linear Classification\nAcademic Year 2026")


# =========================================================
# Page 1: Project Overview
# =========================================================
if selected_page == "📌 1. Project Overview":
    st.markdown('<div class="main-title">Reducing High-Dimensional Biomedical Data for Early Disease Signals</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Interactive Research Demonstration Dashboard — Academic Phases 1–7</div>', unsafe_allow_html=True)

    # Top Metric Banner
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Original Features ($P$)", "54,675", help="Affymetrix Gene Expression Microarray Probe Sets")
    with col2:
        st.metric("Biological Samples ($N$)", "130", help="117 Primary Brain Tumors across 4 subtypes + 13 Normal Controls")
    with col3:
        st.metric("Baseline Balanced Acc.", "96.65%", delta="0.00% vs. PCA 95%", help="5-Fold Stratified CV on all 54,675 features")
    with col4:
        st.metric("Best Evaluated PCA Model", "69.4 PCs", delta="-99.87% Features", help="PCA 95% variance model: best-performing among the three evaluated retention criteria, matching baseline out-of-fold accuracy")

    st.markdown("---")

    col_left, col_right = st.columns([1.5, 1])

    with col_left:
        st.markdown("### 🎯 Project Motivation & Objectives")
        st.markdown("""
        In high-dimensional biomedical datasets, the number of measured molecular features vastly exceeds the number of available biological specimens ($P \\gg N$). This phenomenon, known as the **curse of dimensionality**, creates severe statistical challenges:
        - Extreme computational overhead and memory consumption
        - Risk of overfitting in downstream statistical learning models
        - Substantial feature redundancy due to biological co-expression networks

        **Core Question:** Can unsupervised Principal Component Analysis (PCA) compress 54,675 continuous gene-expression probe sets down to a compact representation without sacrificing linear disease-class separation?
        """)

        st.markdown("### 💡 Key Findings Summary")
        st.markdown(r"""
        1. **Matched Baseline Performance at 99.87% Reduction:** In the evaluated 5-fold cross-validation experiment, the PCA 95% variance model ($k \approx 69.4$ mean components) matched the all-features baseline's out-of-fold predictions exactly (126/130 samples correctly classified, 96.65% balanced accuracy).
        2. **Compact Signal Subspace:** Retaining just **~14 components** (Scree Elbow $k \approx 13.6$, Parallel Analysis $k \approx 14.4$) achieved **$>91.8\%$ balanced accuracy** and **$>93.0\%$ overall accuracy** with a 99.98% dimensionality reduction.
        3. **Geometric & Spectral Dimensionality:** Multiple intrinsic dimensionality estimators independently estimate the effective dimensionality of the data matrix at **~8 to 15 dimensions**, indicating broad compatibility with compact PCA representations.
        """)

    with col_right:
        st.markdown("### ⚠️ Academic Scope & Clinical Notice")
        st.markdown("""
        <div class="warning-box">
        <strong>Important Scientific Scope:</strong><br>
        This dashboard presents a technical academic demonstration of unsupervised dimensionality reduction and linear classification on surgical brain tissue biopsies.<br><br>
        • <strong>No Early-Stage Labels:</strong> The dataset comprises established post-surgical histological tumor categories. It does not contain pre-symptomatic or longitudinal early-disease labels.<br>
        • <strong>Not a Diagnostic Tool:</strong> These models and components are exploratory research benchmarks, not clinically validated diagnostic biomarkers.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔄 Research Pipeline (Phases 1–7)")
        st.markdown("""
        - **Phase 1 & 2:** Data Exploration, Quality Control, and Feature Scaling Analysis
        - **Phase 3:** 54,675-Feature All-Features Baseline Classification
        - **Phase 4:** Exploratory Principal Component Analysis
        - **Phase 5:** Unsupervised Component Retention Criteria (Elbow, Parallel Analysis, 95% Variance)
        - **Phase 6:** Leakage-Free PCA Classification & Solver Convergence Sensitivity
        - **Phase 7:** Intrinsic Dimensionality Estimation (Participation Ratio, MLE, TwoNN)
        """)


# =========================================================
# Page 2: Data Exploration
# =========================================================
elif selected_page == "📊 2. Data Exploration":
    st.markdown("## 📊 Phase 1 & 2: Dataset Exploration and Understanding")
    st.markdown("Detailed structural profiling of the `Brain GSE50161` Affymetrix microarray dataset.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples ($N$)", 130)
    with col2:
        st.metric("Feature Probes ($P$)", "54,675")
    with col3:
        st.metric("Dimensionality Ratio ($P/N$)", "420.6 : 1")
    with col4:
        st.metric("Missing Values", "0 (0.0%)")

    st.markdown("---")

    col_chart, col_table = st.columns([1.3, 1])

    # Class distribution data
    class_df = pd.DataFrame({
        "Tissue Class": ["ependymoma", "glioblastoma", "medulloblastoma", "pilocytic_astrocytoma", "normal"],
        "Sample Count": [46, 34, 22, 15, 13],
        "Proportion (%)": [35.38, 26.15, 16.92, 11.54, 10.00]
    })

    with col_chart:
        fig_classes = px.bar(
            class_df,
            x="Tissue Class",
            y="Sample Count",
            color="Tissue Class",
            color_discrete_map=CLASS_COLORS,
            text="Sample Count",
            title="Sample Distribution Across 5 Neurological Tissue Classes"
        )
        fig_classes.update_traces(textposition="outside")
        fig_classes.update_layout(showlegend=False, yaxis_range=[0, 52])
        st.plotly_chart(fig_classes, use_container_width=True)

    with col_table:
        st.markdown("### 📋 Cohort Composition & Class Imbalance")
        st.dataframe(class_df, hide_index=True, use_container_width=True)
        st.markdown("""
        **Class Imbalance Observations:**
        - **Majority Class:** `ependymoma` ($n=46$, 35.38%)
        - **Minority Class:** `normal` non-tumor controls ($n=13$, 10.00%)
        - **Imbalance Ratio:** $3.54 : 1$
        - **Evaluation Protocol:** Requires **Balanced Accuracy** and **Macro F1-Score** to prevent majority classes from dominating performance metrics.
        """)

    st.markdown("---")
    st.markdown("### 🔬 Probe Sets vs. Biological Genes Note")
    st.markdown("""
    <div class="callout-box">
    <strong>Microarray Architecture Context:</strong><br>
    The 54,675 measured features represent <strong>Affymetrix probe sets</strong> (hybridization target sequences on the Human Genome U133 Plus 2.0 array), not 54,675 unique individual genes. Multiple probe sets frequently interrogate alternative transcripts, exons, or regulatory regions of the same genetic locus. This induces natural biological correlation among features.
    </div>
    """, unsafe_allow_html=True)

    # Expression value statistics
    st.markdown("### 📈 Global Expression Distribution Parameters")
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric("Global Mean Intensity", "7.13")
    with col_stat2:
        st.metric("Global Median Intensity", "6.88")
    with col_stat3:
        st.metric("Intensity Dynamic Range", "2.74 – 14.93")
    with col_stat4:
        st.metric("Global Standard Deviation", "2.10")

    st.caption("Distribution parameters represent preprocessed transformed/normalized hybridization intensities. The exact log2 scale is unverified from raw repository metadata, but the values exhibit a compact, unimodal dynamic range without unphysical outliers.")


# =========================================================
# Page 3: PCA Analysis
# =========================================================
elif selected_page == "📉 3. PCA Analysis":
    st.markdown("## 📉 Phase 4: Principal Component Analysis (PCA)")
    st.markdown("Investigating the orthogonal variance structure and reconstruction error of the 54,675-dimensional space.")

    tab1, tab2, tab3 = st.tabs(["📈 Explained Variance Spectrum", "🌐 2D & 3D Interactive Score Projections", "🔄 Reconstruction Error (MSE)"])

    pca_var = results["pca_variance"]

    with tab1:
        st.markdown("### Interactive Explained Variance Spectrum")

        # Component slider
        selected_k = st.slider("Select Component Index ($k$):", min_value=1, max_value=129, value=14, step=1)
        row_k = pca_var.iloc[selected_k - 1]

        k_col1, k_col2, k_col3, k_col4 = st.columns(4)
        with k_col1:
            st.metric("Selected Component", f"PC{int(row_k['component'])}")
        with k_col2:
            st.metric(r"Individual Variance ($\lambda_k$)", f"{row_k['explained_variance']:.2f}", f"{row_k['explained_variance_ratio']*100:.2f}% of total")
        with k_col3:
            st.metric("Cumulative Variance", f"{row_k['cumulative_explained_variance']*100:.2f}%")
        with k_col4:
            st.metric("Features Eliminated", f"{54675 - selected_k:,}", f"-{((54675 - selected_k)/54675)*100:.2f}%")

        # Plotly dual scree plot
        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(
            x=pca_var["component"],
            y=pca_var["explained_variance_ratio"] * 100,
            name="Individual Variance (%)",
            marker_color="#3498db",
            opacity=0.7
        ))
        fig_scree.add_trace(go.Scatter(
            x=pca_var["component"],
            y=pca_var["cumulative_explained_variance"] * 100,
            name="Cumulative Variance (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#e74c3c", width=2.5),
            marker=dict(size=4)
        ))

        # Add milestone markers
        fig_scree.add_hline(y=95, line_dash="dash", line_color="#16a34a", yref="y2", annotation_text="95% Milestone (PC85)", annotation_position="top left")

        fig_scree.update_layout(
            title="PCA Scree Plot & Cumulative Explained Variance Across 129 Components",
            xaxis_title="Principal Component Number",
            yaxis=dict(title="Individual Explained Variance (%)", side="left"),
            yaxis2=dict(title="Cumulative Explained Variance (%)", side="right", overlaying="y", range=[0, 105]),
            hovermode="x unified",
            legend=dict(x=0.02, y=0.95)
        )
        st.plotly_chart(fig_scree, use_container_width=True)

        # Derive milestone components directly from data
        def get_milestone(df, target):
            match = df[df["cumulative_explained_variance"] >= target]
            if not match.empty:
                r = match.iloc[0]
                return int(r["component"]), float(r["cumulative_explained_variance"]) * 100
            return None, None

        pc50, v50 = get_milestone(pca_var, 0.50)
        pc70, v70 = get_milestone(pca_var, 0.70)
        pc80, v80 = get_milestone(pca_var, 0.80)
        pc90, v90 = get_milestone(pca_var, 0.90)
        pc95, v95 = get_milestone(pca_var, 0.95)

        st.markdown(f"""
        **Variance Concentration Milestones (Derived from `results/pca_variance.csv`):**
        - **50% Variance:** First reached at **PC{pc50}** ({v50:.2f}% cumulative variance).
        - **70% Variance:** First reached at **PC{pc70}** ({v70:.2f}% cumulative variance).
        - **80% Variance:** First reached at **PC{pc80}** ({v80:.2f}% cumulative variance).
        - **90% Variance:** First reached at **PC{pc90}** ({v90:.2f}% cumulative variance).
        - **95% Variance:** First reached at **PC{pc95}** ({v95:.2f}% cumulative variance, removing {54675 - pc95:,} features).
        """)

    with tab2:
        st.markdown("### Interactive 2D & 3D PCA Score Projections")
        st.markdown("Explore how principal components separate histological brain tissue categories in reduced dimensions.")

        with st.spinner("Loading cached PCA score matrix..."):
            pca_scores = compute_pca_scores_cached()

        proj_col1, proj_col2, proj_col3 = st.columns([1, 1, 1])
        with proj_col1:
            x_pc = st.selectbox("X-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=0)
        with proj_col2:
            y_pc = st.selectbox("Y-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=1)
        with proj_col3:
            enable_3d = st.checkbox("Enable 3D Projection", value=False)
            if enable_3d:
                z_pc = st.selectbox("Z-Axis Component:", [f"PC{i}" for i in range(1, 11)], index=2)

        if enable_3d:
            fig_proj = px.scatter_3d(
                pca_scores,
                x=x_pc,
                y=y_pc,
                z=z_pc,
                color="type",
                color_discrete_map=CLASS_COLORS,
                hover_name=pca_scores.index,
                title=f"3D PCA Score Projection: {x_pc} vs. {y_pc} vs. {z_pc}",
                opacity=0.85
            )
            fig_proj.update_traces(marker=dict(size=5))
            fig_proj.update_layout(height=650)
            st.plotly_chart(fig_proj, use_container_width=True)
        else:
            fig_proj = px.scatter(
                pca_scores,
                x=x_pc,
                y=y_pc,
                color="type",
                color_discrete_map=CLASS_COLORS,
                hover_name=pca_scores.index,
                title=f"2D PCA Score Projection: {x_pc} vs. {y_pc}",
                opacity=0.85
            )
            fig_proj.update_traces(marker=dict(size=8, line=dict(width=0.8, color="DarkSlateGrey")))
            fig_proj.update_layout(height=550)
            st.plotly_chart(fig_proj, use_container_width=True)

        st.caption("Hover over individual points to inspect sample IDs and tissue labels. Notice the strong natural separation of glioblastoma and medulloblastoma along PC1 and PC2.")

    with tab3:
        st.markdown("### Full-Dataset In-Sample Exploratory Reconstruction Error (Phase 4)")
        pca_recon = results["pca_reconstruction"]

        fig_recon = px.line(
            pca_recon,
            x="n_components",
            y="reconstruction_mse",
            markers=True,
            title="In-Sample Exploratory PCA Reconstruction MSE vs. Retained Components (Phase 4)",
            labels={"n_components": "Number of Retained Components ($k$)", "reconstruction_mse": "In-Sample Reconstruction MSE"}
        )
        fig_recon.update_traces(line_color="#8e44ad", line_width=2.5, marker=dict(size=7))
        fig_recon.add_vline(x=85, line_dash="dash", line_color="#e74c3c", annotation_text="95% Variance (k=85)")
        st.plotly_chart(fig_recon, use_container_width=True)

        st.markdown(r"""
        **Methodological Distinction on Reconstruction Metrics:**
        - **In-Sample Exploratory Error (Shown Above, Phase 4):** Evaluates how closely the full training matrix is reconstructed by inverting the projection ($\hat{\mathbf{X}} = \mathbf{Z}_k \mathbf{W}_k^T + \boldsymbol{\mu}$) without sample splitting ($\|\mathbf{X} - \hat{\mathbf{X}}\|_F^2 / (NP)$). MSE decreases monotonically from **0.3495** at $k=2$ to **0.0000** at $k=129$ (exact in-sample fit).
        - **Held-Out Validation Error (Phase 6):** Evaluated strictly on held-out validation folds using training-fold PCA projection matrices:
          - PCA 95% Variance ($k \approx 69.4$): Held-out MSE = **0.1687 +/- 0.0090**
          - PCA Parallel Analysis ($k \approx 14.4$): Held-out MSE = **0.2109 +/- 0.0131**
          - PCA Scree Elbow ($k \approx 13.6$): Held-out MSE = **0.2143 +/- 0.0169**
        """)


# =========================================================
# Page 4: Component Selection
# =========================================================
elif selected_page == "🎯 4. Component Selection":
    st.markdown("## 🎯 Phase 5: Principal Component Retention and Selection")
    st.markdown("Evaluating where to truncate the component spectrum using three unsupervised mathematical criteria.")

    comp_sel = results["component_selection"]

    col_table, col_diag = st.columns([1.2, 1])

    with col_table:
        st.markdown("### 📋 Comparison of Evaluated Retention Criteria")
        st.dataframe(comp_sel, hide_index=True, use_container_width=True)

        st.markdown(r"""
        #### Criteria Definitions:
        1. **95% Cumulative Variance ($k=85$):**  
           Selects the smallest component index capturing $\ge 95\%$ of in-sample variance. Conservative benchmark prioritizing complete information preservation.
        2. **Scree Plot / Elbow Method ($k=14$):**  
           Identifies the point of maximum geometric curvature on the variance curve using the normalized **Maximum-Distance-to-Chord Method** across all 129 components.
        3. **Horn's Parallel Analysis ($k=17$):**  
           Permutation-based Monte Carlo procedure (100 column-wise randomizations) that retains components exceeding the 95th-percentile eigenvalue threshold of randomized correlation-free data.
        """)

    with col_diag:
        # Visual comparison bar chart
        fig_sel_bar = px.bar(
            comp_sel,
            x="method",
            y="n_components",
            color="method",
            color_discrete_map={
                "95% Variance": "#e74c3c",
                "Scree Elbow": "#3498db",
                "Parallel Analysis": "#27ae60"
            },
            text="n_components",
            title="Retained Component Counts by Selection Method"
        )
        fig_sel_bar.update_traces(textposition="outside")
        fig_sel_bar.update_layout(showlegend=False, yaxis_range=[0, 100], yaxis_title="Retained Components ($k$)")
        st.plotly_chart(fig_sel_bar, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔍 Why Do Selection Methods Disagree?")
    st.markdown("""
    - **Heuristic Subspace vs. Conservative Threshold:** Scree Elbow ($k=14$) and Parallel Analysis ($k=17$) identify the boundary between **major biological signal components** and trailing low-variance components.
    - **Variance Preservation:** The 95% variance criterion ($k=85$) ensures that subtle residual variances are preserved, which proves critical for discriminating subtle adjacent tumor subtypes in downstream classification.
    """)


# =========================================================
# Page 5: Classification Results
# =========================================================
elif selected_page == "🏆 5. Classification Results":
    st.markdown("## 🏆 Phase 6: PCA-Based Classification and Model Evaluation")
    st.markdown("Comparing PCA-reduced classifiers against the 54,675-feature baseline under strictly leakage-free 5-fold cross-validation.")

    # Top metrics comparing Baseline vs PCA 95%
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Baseline Balanced Acc.", "96.65%", help="All 54,675 features (L2 Logistic Regression)")
    with c2:
        st.metric("PCA 95% Balanced Acc.", "96.65%", delta="0.00% difference", help="Matches baseline linear performance on all 130 samples")
    with c3:
        st.metric("PCA Scree Elbow Balanced Acc.", "92.57%", delta="-4.08 pp vs. Baseline", help="~13.6 components in CV")
    with c4:
        st.metric("PCA Parallel Analysis Balanced Acc.", "91.81%", delta="-4.84 pp vs. Baseline", help="~14.4 components in CV")

    st.markdown("---")

    class_tab1, class_tab2, class_tab3 = st.tabs(["📊 Performance Benchmark", "🎯 Confusion Matrix & Error Analysis", "⚙️ Solver Convergence Sensitivity"])

    base_metrics = results["baseline_metrics"]
    pca_metrics = results["pca_classification_metrics"]

    with class_tab1:
        st.markdown("### Cross-Validation Metric Comparison Across Methods")

        # Aggregate summary table
        base_orig = base_metrics[base_metrics["model"].str.contains("Original Scale")]
        summary_rows = [
            {
                "Method": "All-Features Baseline",
                "Mean Components": 54675.0,
                "Dimensionality Reduction (%)": "0.00%",
                "Balanced Accuracy": f"{base_orig['balanced_accuracy'].mean():.4f} +/- {base_orig['balanced_accuracy'].std(ddof=1):.4f}",
                "Macro F1-Score": f"{base_orig['macro_f1'].mean():.4f} +/- {base_orig['macro_f1'].std(ddof=1):.4f}",
                "Overall Accuracy": f"{base_orig['accuracy'].mean():.4f} +/- {base_orig['accuracy'].std(ddof=1):.4f}"
            }
        ]

        for method_name in ["PCA 95% Variance", "PCA Scree Elbow", "PCA Parallel Analysis"]:
            sub_m = pca_metrics[pca_metrics["method"] == method_name]
            k_mean = sub_m["n_components"].mean()
            red_pct = ((54675 - k_mean) / 54675) * 100
            summary_rows.append({
                "Method": method_name,
                "Mean Components": round(k_mean, 1),
                "Dimensionality Reduction (%)": f"{red_pct:.2f}%",
                "Balanced Accuracy": f"{sub_m['balanced_accuracy'].mean():.4f} +/- {sub_m['balanced_accuracy'].std(ddof=1):.4f}",
                "Macro F1-Score": f"{sub_m['macro_f1'].mean():.4f} +/- {sub_m['macro_f1'].std(ddof=1):.4f}",
                "Overall Accuracy": f"{sub_m['accuracy'].mean():.4f} +/- {sub_m['accuracy'].std(ddof=1):.4f}"
            })

        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

        # Plotly comparison bar chart with fold standard deviation error bars
        chart_data = []
        for row in summary_rows:
            b_acc = float(row["Balanced Accuracy"].split(" +/- ")[0])
            b_sd = float(row["Balanced Accuracy"].split(" +/- ")[1])
            m_f1 = float(row["Macro F1-Score"].split(" +/- ")[0])
            m_sd = float(row["Macro F1-Score"].split(" +/- ")[1])
            o_acc = float(row["Overall Accuracy"].split(" +/- ")[0])
            o_sd = float(row["Overall Accuracy"].split(" +/- ")[1])
            chart_data.extend([
                {"Method": row["Method"], "Metric": "Balanced Accuracy", "Score": b_acc, "SD": b_sd},
                {"Method": row["Method"], "Metric": "Macro F1", "Score": m_f1, "SD": m_sd},
                {"Method": row["Method"], "Metric": "Overall Accuracy", "Score": o_acc, "SD": o_sd}
            ])

        chart_df = pd.DataFrame(chart_data)
        fig_class_comp = px.bar(
            chart_df,
            x="Method",
            y="Score",
            error_y="SD",
            color="Metric",
            barmode="group",
            title="Cross-Validation Classification Performance by Method (Mean +/- Fold Sample SD)",
            color_discrete_sequence=["#1f77b4", "#2ca02c", "#ff7f0e"]
        )
        fig_class_comp.update_layout(yaxis_range=[0.75, 1.05])
        st.plotly_chart(fig_class_comp, use_container_width=True)
        st.caption("Error bars represent the sample standard deviation (ddof=1) across the 5 cross-validation folds.")

    with class_tab2:
        st.markdown("### Interactive Out-of-Fold Confusion Matrices")
        preds_df = results["pca_classification_predictions"]

        pred_model = st.selectbox(
            "Select Classification Model to Inspect:",
            [
                "PCA 95% Variance (Matches Baseline Predictions)",
                "PCA Scree Elbow",
                "PCA Parallel Analysis"
            ]
        )

        col_map = {
            "PCA 95% Variance (Matches Baseline Predictions)": "pred_pca_95_variance",
            "PCA Scree Elbow": "pred_pca_scree_elbow",
            "PCA Parallel Analysis": "pred_pca_parallel_analysis"
        }
        pred_col = col_map[pred_model]

        labels = ["ependymoma", "glioblastoma", "medulloblastoma", "normal", "pilocytic_astrocytoma"]
        cm = confusion_matrix(preds_df["true_label"], preds_df[pred_col], labels=labels)

        # Plot confusion matrix
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="True Class", color="Sample Count"),
            text_auto=True,
            title=f"Out-of-Fold Confusion Matrix — {pred_model}"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # Misclassification breakdown
        errors = preds_df[preds_df["true_label"] != preds_df[pred_col]]
        st.markdown(f"**Misclassified Samples:** {len(errors)} / 130 samples ({len(errors)/130*100:.1f}% error rate)")
        st.dataframe(errors[["sample", "fold", "true_label", pred_col]], hide_index=True, use_container_width=True)

    with class_tab3:
        st.markdown("### ⚙️ Convergence Sensitivity Analysis (`max_iter=2000`)")
        st.markdown("""
        To investigate whether the `ConvergenceWarning` observed in compact models at `max_iter=500` affected decision boundaries, we re-fit all models with `max_iter=2000`.
        """)

        sens_conv = results["pca_convergence_sensitivity"]
        st.dataframe(sens_conv, hide_index=True, use_container_width=True)

        st.markdown("""
        <div class="callout-box">
        <strong>Sensitivity Diagnostic Findings:</strong><br>
        1. <strong>Full Convergence Achieved:</strong> Every fit across all folds converged completely at max_iter=2000 (reaching stopping criteria between 318 and 1,732 iterations).<br>
        2. <strong>0 / 130 Prediction Changes:</strong> Out-of-fold sample predictions were 100% identical between 500 and 2000 iterations.<br>
        3. <strong>Loss Boundary Stability:</strong> Confirms that decision boundaries had already settled into their asymptotic optimum at 500 iterations.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# Page 6: Intrinsic Dimensionality
# =========================================================
elif selected_page == "📐 6. Intrinsic Dimensionality":
    st.markdown("## 📐 Phase 7: Intrinsic Dimensionality Estimation")
    st.markdown("Estimating the effective geometric and spectral degrees of freedom of the gene-expression manifold.")

    # Top metrics
    id_df = results["intrinsic_dimensionality"]
    id_sens = results["intrinsic_dimensionality_sensitivity"]

    pr_val = id_df.loc[id_df["method"] == "Participation Ratio", "estimated_dimension"].values[0]
    mle_mean_val = id_df.loc[id_df["method"] == "Levina-Bickel MLE (Local Mean)", "estimated_dimension"].values[0]
    mle_pool_val = id_df.loc[id_df["method"] == "Levina-Bickel MLE (Pooled)", "estimated_dimension"].values[0]
    twonn_full_val = id_df.loc[id_df["configuration"].str.contains("N=129"), "estimated_dimension"].values[0]
    twonn_trim_val = id_df.loc[id_df["configuration"].str.contains("N=116"), "estimated_dimension"].values[0]

    id_c1, id_c2, id_c3, id_c4 = st.columns(4)
    with id_c1:
        st.metric(r"Participation Ratio ($D_{\mathrm{PR}}$)", f"{pr_val:.2f}", help="Global spectral variance dimension (Full 129 components)")
    with id_c2:
        st.metric("TwoNN (Full / 90% Trim)", f"{twonn_full_val:.2f} / {twonn_trim_val:.2f}", help="Minimal neighborhood ratio Pareto scaling (N=129 / N=116)")
    with id_c3:
        st.metric("MLE Local Mean ($k=10$)", f"{mle_mean_val:.2f}", help="Sample arithmetic mean of local MLE estimates across 130 samples")
    with id_c4:
        st.metric("MLE Pooled ($k=10$)", f"{mle_pool_val:.2f}", help="Joint harmonic mean MLE across all 130 samples")

    st.markdown("---")

    id_tab1, id_tab2, id_tab3 = st.tabs(["📊 Estimator Comparison", "🔍 MLE & TwoNN Sensitivity", "📈 Synthesis with PCA Benchmarks"])

    with id_tab1:
        st.markdown("### Primary Intrinsic Dimensionality Estimates")
        st.dataframe(id_df.iloc[:5], hide_index=True, use_container_width=True)

        # Plotly bar chart
        methods_display = [
            "TwoNN (Full, N=129)",
            "TwoNN (90% Trim, N=116)",
            "Levina-Bickel MLE (Local Mean, k=10)",
            "Levina-Bickel MLE (Pooled, k=10)",
            "Participation Ratio (Full Spectrum)"
        ]
        vals_display = [twonn_full_val, twonn_trim_val, mle_mean_val, mle_pool_val, pr_val]
        colors_display = ["#2b5c8f", "#4682b4", "#2e8b57", "#8c564b", "#d95f02"]

        fig_id_comp = go.Figure()
        fig_id_comp.add_trace(go.Bar(
            x=methods_display,
            y=vals_display,
            marker_color=colors_display,
            text=[f"{v:.2f}" for v in vals_display],
            textposition="outside"
        ))
        fig_id_comp.add_hline(y=pr_val, line_dash="dash", line_color="#d95f02", annotation_text=f"Participation Ratio = {pr_val:.2f}")
        fig_id_comp.update_layout(
            title="Comparison of Primary Intrinsic Dimensionality Estimates",
            yaxis_title="Estimated Dimension",
            yaxis_range=[0, 18]
        )
        st.plotly_chart(fig_id_comp, use_container_width=True)

    with id_tab2:
        st.markdown("### Sensitivity Diagnostics")
        col_mle, col_twonn = st.columns(2)

        with col_mle:
            st.markdown("#### (a) Levina–Bickel MLE Neighborhood Sensitivity ($k$)")
            mle_rows = id_sens[id_sens["method"].str.contains("MLE")]
            mle_mean_df = mle_rows[mle_rows["method"].str.contains("Local Mean")]
            mle_pool_df = mle_rows[mle_rows["method"].str.contains("Pooled")]

            fig_mle_sens = go.Figure()
            fig_mle_sens.add_trace(go.Scatter(
                x=mle_mean_df["value"],
                y=mle_mean_df["estimated_dimension"],
                mode="lines+markers",
                name="Local Mean m_i",
                line=dict(color="#2e8b57", width=2.5),
                marker=dict(size=8)
            ))
            fig_mle_sens.add_trace(go.Scatter(
                x=mle_pool_df["value"],
                y=mle_pool_df["estimated_dimension"],
                mode="lines+markers",
                name="Pooled (Harmonic) MLE",
                line=dict(color="#8c564b", width=2, dash="dash"),
                marker=dict(size=7)
            ))
            fig_mle_sens.update_layout(
                xaxis_title="Neighborhood Size ($k$)",
                yaxis_title="Estimated Dimension",
                yaxis_range=[6, 18],
                hovermode="x unified"
            )
            st.plotly_chart(fig_mle_sens, use_container_width=True)

            st.markdown("""
            **Why Local Mean and Pooled MLE Disagree:**
            - By the **AM–HM inequality**, the harmonic mean of positive numbers is strictly less than their arithmetic mean.
            - Sample sparsity causes high local variance; samples with unusually small distance ratios produce large local dimensions pulling the arithmetic mean upward (10.0–15.4), while pooled harmonic MLE averages log-ratios before inversion (8.1–9.1).
            """)

        with col_twonn:
            st.markdown("#### (b) TwoNN Fitting & Trimming Accounting")
            twonn_rows = id_sens[id_sens["method"].str.contains("TwoNN")]
            st.dataframe(twonn_rows, hide_index=True, use_container_width=True)

            st.markdown(r"""
            **Explicit TwoNN Protocol:**
            - **Valid Points:** Ranks $i = 1, \dots, 129$ ($N=129$ points). Endpoint $i=130$ ($F=1.0$) is excluded because $-\log(1-1)$ is undefined.
            - **Full Fit:** $d = 10.9060$ on all 129 points.
            - **90% Trimmed Fit:** $d = 11.7331$ on first 116 points (excluding upper 10% highest ratios).
            """)

    with id_tab3:
        st.markdown("### Synthesis: Intrinsic Dimensions vs. PCA Selection Benchmarks")

        fig_synth = go.Figure()

        bench_labels = [
            "TwoNN (Full, N=129)", "TwoNN (90% Trim, N=116)", "MLE (Local Mean, k=10)", "MLE (Pooled, k=10)", "Participation Ratio",
            "PCA Scree Elbow (Full)", "PCA Scree Elbow (CV Mean)", "PCA Parallel Analysis (Full)", "PCA Parallel Analysis (CV Mean)",
            "PCA 95% Variance (Full)", "PCA 95% Variance (CV Mean)"
        ]
        bench_vals = [
            twonn_full_val, twonn_trim_val, mle_mean_val, mle_pool_val, pr_val,
            14.0, 13.6, 17.0, 14.4, 85.0, 69.4
        ]
        bench_colors = [
            "#2e8b57", "#2e8b57", "#2e8b57", "#2e8b57", "#d95f02",
            "#3498db", "#3498db", "#27ae60", "#27ae60",
            "#e74c3c", "#e74c3c"
        ]

        fig_synth.add_trace(go.Bar(
            y=bench_labels[::-1],
            x=bench_vals[::-1],
            orientation="h",
            marker_color=bench_colors[::-1],
            text=[f"{v:.1f}" for v in bench_vals[::-1]],
            textposition="outside"
        ))
        fig_synth.update_layout(
            title="Intrinsic Dimensionality vs. PCA Component Retention Benchmarks",
            xaxis_title="Number of Dimensions / Retained Components",
            xaxis_range=[0, 100],
            height=500
        )
        st.plotly_chart(fig_synth, use_container_width=True)

        st.markdown("""
        <div class="callout-box">
        <strong>Scientific Conclusion on Alignment:</strong><br>
        Intrinsic-dimensionality estimates (~8 to 15 dimensions) are <strong>broadly compatible</strong> with the compact PCA representations (Scree Elbow at ~14 and Parallel Analysis at ~14–17), but do not mathematically validate their exact component cutoffs.<br>
        While ~14 components capture the primary tissue manifold (>92% balanced accuracy), matching the all-features baseline requires retaining components up to the 95% variance threshold (~69.4 components).
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# Page 7: Conclusions & Limitations
# =========================================================
elif selected_page == "📋 7. Conclusions & Limitations":
    st.markdown("## 📋 Phase 8: Project Conclusions and Academic Limitations")
    st.markdown("Comprehensive synthesis of findings, methodological boundaries, and future directions.")

    col_conc, col_lim = st.columns(2)

    with col_conc:
        st.markdown("### 🎯 Core Scientific Conclusions")
        st.markdown(r"""
        1. **Vast Redundancy in High Dimensions:**  
           The original 54,675 probe features exhibit massive collinearity. In our 5-fold cross-validation experiment, the PCA 95% variance model matched the baseline's out-of-fold classification accuracy while eliminating **over 99.8% of input features** (~69 components vs. 54,675 features).
        2. **Hierarchical Manifold Structure:**  
           - **Compact Subspace (~14 Components):** Sufficient to achieve **$>91.8\%$ balanced accuracy** and separate major phenotypic classes (glioblastoma, medulloblastoma, normal controls).
           - **High-Variance Subspace (~69–85 Components):** Matched the all-features baseline's out-of-fold predictions (126/130 correct predictions, 96.65% balanced accuracy), resolving subtle boundaries between adjacent tumor subclasses.
        3. **Independent Geometric Compatibility:**  
           Local nearest-neighbor estimators (TwoNN, Levina–Bickel MLE) and global spectral metrics (Participation Ratio) estimate an effective dimensionality of **~8 to 15**, indicating broad compatibility with compact representations without proving an exact mathematical dimension.
        4. **Leakage-Free Validation:**  
           Strict isolation of training and validation folds verified that unsupervised PCA projections generalize robustly to unseen held-out patients.
        """)

    with col_lim:
        st.markdown("### ⚠️ Methodological Limitations")
        st.markdown(r"""
        1. **Severe High-Dimensionality ($P \gg N$):**  
           With only $N = 130$ samples and $P = 54,675$ features, the maximum mathematical rank of the centered data matrix is strictly bounded by $\min(N - 1, P) = 129$.
        2. **Class Imbalance:**  
           The cohort exhibits moderate imbalance ($3.54 : 1$ ratio between ependymoma and normal tissue), with normal controls constituting only $10.0\%$ of samples.
        3. **Cross-Sectional Biopsy Cohort:**  
           All samples represent established, post-surgical histological biopsies. The dataset contains **no longitudinal or pre-symptomatic early-disease labels**.
        4. **No Biological Causality:**  
           Intrinsic dimensionality characterizes the multivariate statistical distribution of probe measurements; it does not identify causal oncogenes or disease drivers.
        5. **Research Demonstration Only:**  
           This system is an academic research demonstration and is **not clinically validated** for patient diagnosis.
        """)

    st.markdown("---")
    st.markdown("### 📚 Summary of Completed Deliverables")
    st.markdown("""
    - **Phase 1 & 2:** `notebooks/01_data_exploration.ipynb`, `notebooks/02_data_preprocessing.ipynb`, `results/dataset_exploration_report.md`
    - **Phase 3:** `notebooks/03_baseline_model.ipynb`, `results/baseline_metrics.csv`, `results/baseline_summary.md`
    - **Phase 4:** `notebooks/04_pca_analysis.ipynb`, `results/pca_variance.csv`, `results/pca_reconstruction.csv`, `results/pca_summary.md`
    - **Phase 5:** `notebooks/05_component_selection.ipynb`, `results/component_selection.csv`, `results/component_selection_summary.md`
    - **Phase 6:** `notebooks/06_model_evaluation.ipynb`, `results/pca_classification_metrics.csv`, `results/pca_classification_predictions.csv`, `results/pca_convergence_sensitivity.csv`, `results/pca_classification_summary.md`
    - **Phase 7:** `notebooks/07_intrinsic_dimensionality.ipynb`, `results/intrinsic_dimensionality.csv`, `results/intrinsic_dimensionality_sensitivity.csv`, `results/intrinsic_dimensionality_summary.md`
    - **Phase 8:** `dashboard/app.py`, `dashboard/utils.py`, `dashboard/requirements.txt`, `dashboard/README.md`
    """)
