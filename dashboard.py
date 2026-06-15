import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="MediSynth Insight",
    page_icon="🏥",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #f4f8fb;
}

.block-container {
    padding-top: 1rem;
}

.metric-card {
    background-color: white;
    padding: 15px;
    border-radius: 15px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
}

[data-testid="stMetric"] {
    background-color: white;
    text-align: center;
    padding: 15px;
    border-radius: 15px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div style="
background: linear-gradient(90deg,#0E4C92,#4FACFE);
padding:25px;
border-radius:20px;
text-align:center;
color:white;
margin-bottom:20px;
">
<h1>🏥 MediSynth Insight</h1>
<p>Synthetic Healthcare Intelligence & Analytics Platform</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("healthcare_normalized.csv")

df = load_data()

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🏥 Dashboard Controls")

st.sidebar.markdown("---")

selected_rows = st.sidebar.slider(
    "Rows to Preview",
    min_value=5,
    max_value=min(len(df), 100),
    value=10
)

selected_viz = st.sidebar.selectbox(
    "Select Visualization",
    [
        "Histogram",
        "Scatter Plot",
        "Box Plot",
        "Line Chart",
        "Bar Chart",
        "Pie Chart",
        "Correlation Heatmap",
        "Scatter Matrix"
    ]
)

st.sidebar.markdown("---")

st.sidebar.download_button(
    label="📥 Download Dataset",
    data=df.to_csv(index=False),
    file_name="healthcare_dataset.csv",
    mime="text/csv"
)

# =====================================================
# KPI SECTION
# =====================================================

st.subheader("📊 Hospital Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Records",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Features",
        len(df.columns)
    )

with col3:
    st.metric(
        "Numeric Columns",
        len(numeric_cols)
    )

with col4:
    st.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

st.markdown("<br>", unsafe_allow_html=True)

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Dashboard",
    "📊 Visualizations",
    "🧹 Data Quality",
    "📄 Dataset Explorer"
])

# =====================================================
# TAB 1 - DASHBOARD
# =====================================================

with tab1:

    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"Rows: {df.shape[0]}")

    with col2:
        st.info(f"Columns: {df.shape[1]}")

    st.dataframe(
        df.head(selected_rows),
        use_container_width=True
    )

# =====================================================
# TAB 2 - VISUALIZATIONS
# =====================================================

with tab2:

    st.subheader("Interactive Visualizations")

    # HISTOGRAM
    if selected_viz == "Histogram":

        col = st.selectbox(
            "Select Numeric Column",
            numeric_cols
        )

        fig = px.histogram(
            df,
            x=col,
            nbins=25,
            title=f"Distribution of {col}",
            template="plotly_white"
        )

        fig.update_layout(title_x=0.5)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # SCATTER
    elif selected_viz == "Scatter Plot":

        x_col = st.selectbox(
            "X Axis",
            numeric_cols
        )

        y_col = st.selectbox(
            "Y Axis",
            numeric_cols,
            index=min(1, len(numeric_cols)-1)
        )

        color_col = st.selectbox(
            "Color By",
            [None] + categorical_cols
        )

        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            template="plotly_white",
            title=f"{x_col} vs {y_col}"
        )

        fig.update_layout(title_x=0.5)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # BOX PLOT
    elif selected_viz == "Box Plot":

        col = st.selectbox(
            "Select Numeric Column",
            numeric_cols
        )

        fig = px.box(
            df,
            y=col,
            template="plotly_white",
            title=f"Box Plot of {col}"
        )

        fig.update_layout(title_x=0.5)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # LINE CHART
    elif selected_viz == "Line Chart":

        x_col = st.selectbox(
            "X Axis",
            df.columns
        )

        y_col = st.selectbox(
            "Y Axis",
            numeric_cols
        )

        fig = px.line(
            df,
            x=x_col,
            y=y_col,
            template="plotly_white",
            title=f"{y_col} Trend"
        )

        fig.update_layout(title_x=0.5)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # BAR CHART
    elif selected_viz == "Bar Chart":

        col = st.selectbox(
            "Categorical Column",
            categorical_cols
        )

        counts = df[col].value_counts()

        fig = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x": col, "y": "Count"},
            template="plotly_white",
            title=f"{col} Distribution"
        )

        fig.update_layout(title_x=0.5)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # PIE CHART
    elif selected_viz == "Pie Chart":

        col = st.selectbox(
            "Categorical Column",
            categorical_cols
        )

        counts = df[col].value_counts()

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            title=f"{col} Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # HEATMAP
    elif selected_viz == "Correlation Heatmap":

        if len(numeric_cols) > 1:

            corr = df[numeric_cols].corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title="Correlation Heatmap"
            )

            fig.update_layout(title_x=0.5)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.warning(
                "Need at least two numeric columns."
            )

    # SCATTER MATRIX
    elif selected_viz == "Scatter Matrix":

        if len(numeric_cols) >= 2:

            cols = numeric_cols[:5]

            fig = px.scatter_matrix(
                df,
                dimensions=cols,
                title="Feature Relationships"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.warning(
                "Need at least two numeric columns."
            )

# =====================================================
# TAB 3 - DATA QUALITY
# =====================================================

with tab3:

    st.subheader("🧹 Data Quality Report")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col2:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    with col3:
        st.metric(
            "Columns",
            len(df.columns)
        )

    st.markdown("---")

    st.subheader("Missing Values by Column")

    missing = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        missing,
        use_container_width=True
    )

# =====================================================
# TAB 4 - DATASET EXPLORER
# =====================================================

with tab4:

    st.subheader("📄 Dataset Explorer")

    selected_columns = st.multiselect(
        "Select Columns",
        df.columns,
        default=df.columns[:min(5, len(df.columns))]
    )

    st.dataframe(
        df[selected_columns].head(100),
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(
        dtype_df,
        use_container_width=True
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:gray'>
MediSynth Insight | Synthetic Healthcare Intelligence & Analytics Platform
</div>
""",
unsafe_allow_html=True
)