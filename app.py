import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diwali Sales Intelligence",
    page_icon="🪔",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

MODEL_FILE = BASE_DIR / "models" / "sales_amount_prediction.pkl"
SEGMENT_FILE = BASE_DIR / "outputs" / "customer_segments.csv"
MODEL_RESULTS_FILE = BASE_DIR / "outputs" / "ml_model_comparison.csv"

# --------------------------------------------------
# 3. LOAD DATA AND MODEL
# --------------------------------------------------

# --------------------------------------------------
# 3. LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_resource
def get_database_engine():
    """Create and cache the PostgreSQL connection engine."""

    connection_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "diwali_sales_db"),
    )

    return create_engine(connection_url, pool_pre_ping=True)


@st.cache_data(ttl=60)
def load_sales_data():
    """Load sales records from PostgreSQL."""

    query = text("""
        SELECT
            user_id AS "User_ID",
            cust_name AS "Cust_name",
            product_id AS "Product_ID",
            gender AS "Gender",
            age_group AS "Age_Group",
            age AS "Age",
            marital_status AS "Marital_Status",
            state AS "State",
            zone AS "Zone",
            occupation AS "Occupation",
            product_category AS "Product_Category",
            orders AS "Orders",
            amount AS "Amount"
        FROM diwali_sales
        ORDER BY user_id
    """)

    engine = get_database_engine()

    with engine.connect() as connection:
        data = pd.read_sql(query, connection)

    if data.empty:
        raise ValueError(
            "The diwali_sales table is empty. "
            "Import the cleaned dataset into PostgreSQL first."
        )

    return data


@st.cache_data
def load_segments(file_path):
    return pd.read_csv(file_path)


@st.cache_resource
def load_prediction_model(file_path):
    return joblib.load(file_path)


# Load sales data from PostgreSQL
try:
    df = load_sales_data()

    st.sidebar.success("Connected to PostgreSQL")

except Exception as error:
    st.error(
        "Unable to load sales data from PostgreSQL. "
        "Check your database settings and connection."
    )

    st.exception(error)
    st.stop()


# Load customer segmentation data
if SEGMENT_FILE.exists():
    customer_data = load_segments(str(SEGMENT_FILE))
else:
    customer_data = pd.DataFrame()


# Load the trained prediction model
if MODEL_FILE.exists():
    prediction_model = load_prediction_model(str(MODEL_FILE))
else:
    prediction_model = None


# --------------------------------------------------
# 4. TITLE AND SIDEBAR
# --------------------------------------------------

st.title("🪔 Diwali Sales Intelligence Dashboard")

st.markdown(
    """
    Explore sales performance, customer purchasing patterns,
    customer segments, and machine learning predictions.
    """
)

st.sidebar.header("Dashboard Controls")

st.sidebar.caption(
    "Use the filters below to explore the sales dataset."
)

# --------------------------------------------------
# 5. SIDEBAR FILTERS
# --------------------------------------------------

filtered_df = df.copy()

if "Gender" in df.columns:
    gender_options = sorted(
        df["Gender"].dropna().astype(str).unique().tolist()
    )

    selected_genders = st.sidebar.multiselect(
        "Gender",
        options=gender_options,
        default=gender_options,
    )

    filtered_df = filtered_df[
        filtered_df["Gender"].astype(str).isin(selected_genders)
    ]

if "Age_Group" in df.columns:
    age_options = sorted(
        df["Age_Group"].dropna().astype(str).unique().tolist()
    )

    selected_ages = st.sidebar.multiselect(
        "Age Group",
        options=age_options,
        default=age_options,
    )

    filtered_df = filtered_df[
        filtered_df["Age_Group"].astype(str).isin(selected_ages)
    ]

if "State" in df.columns:
    state_options = sorted(
        df["State"].dropna().astype(str).unique().tolist()
    )

    selected_states = st.sidebar.multiselect(
        "State",
        options=state_options,
        default=state_options,
    )

    filtered_df = filtered_df[
        filtered_df["State"].astype(str).isin(selected_states)
    ]

if "Product_Category" in df.columns:
    category_options = sorted(
        df["Product_Category"].dropna().astype(str).unique().tolist()
    )

    selected_categories = st.sidebar.multiselect(
        "Product Category",
        options=category_options,
        default=category_options,
    )

    filtered_df = filtered_df[
        filtered_df["Product_Category"].astype(str).isin(
            selected_categories
        )
    ]


# --------------------------------------------------
# 6. SALES OVERVIEW
# --------------------------------------------------

st.header("📊 Sales Overview")

total_sales = filtered_df["Amount"].sum()
average_sales = filtered_df["Amount"].mean()
customer_count = filtered_df["User_ID"].nunique()
record_count = len(filtered_df)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Sales Amount",
    f"₹{total_sales:,.0f}",
)

col2.metric(
    "Average Amount per Record",
    f"₹{average_sales:,.2f}",
)

col3.metric(
    "Unique Customers",
    f"{customer_count:,}",
)

col4.metric(
    "Dataset Records",
    f"{record_count:,}",
)

st.caption(
    "Sales figures represent recorded Amount values in the cleaned dataset. "
    "They should not be interpreted as verified profit or net revenue."
)

st.divider()


# --------------------------------------------------
# 7. SALES ANALYSIS
# --------------------------------------------------

st.header("📈 Sales Analysis")

left_col, right_col = st.columns(2)

with left_col:
    if not filtered_df.empty:
        gender_sales = (
            filtered_df.groupby("Gender", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
        )

        fig_gender = px.bar(
            gender_sales,
            x="Gender",
            y="Amount",
            title="Sales Amount by Gender",
            text_auto=".2s",
        )

        fig_gender.update_layout(
            yaxis_title="Sales Amount (₹)",
            xaxis_title="Gender",
        )

        st.plotly_chart(fig_gender, use_container_width=True)

with right_col:
    if not filtered_df.empty:
        age_sales = (
            filtered_df.groupby("Age_Group", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
        )

        fig_age = px.bar(
            age_sales,
            x="Age_Group",
            y="Amount",
            title="Sales Amount by Age Group",
            text_auto=".2s",
        )

        fig_age.update_layout(
            yaxis_title="Sales Amount (₹)",
            xaxis_title="Age Group",
        )

        st.plotly_chart(fig_age, use_container_width=True)


left_col, right_col = st.columns(2)

with left_col:
    if not filtered_df.empty:
        state_sales = (
            filtered_df.groupby("State", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
            .head(10)
        )

        fig_state = px.bar(
            state_sales.sort_values("Amount"),
            x="Amount",
            y="State",
            orientation="h",
            title="Top 10 States by Sales Amount",
            text_auto=".2s",
        )

        fig_state.update_layout(
            xaxis_title="Sales Amount (₹)",
            yaxis_title="State",
        )

        st.plotly_chart(fig_state, use_container_width=True)

with right_col:
    if not filtered_df.empty:
        category_sales = (
            filtered_df.groupby(
                "Product_Category", as_index=False
            )["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
            .head(10)
        )

        fig_category = px.bar(
            category_sales,
            x="Product_Category",
            y="Amount",
            title="Top Product Categories",
            text_auto=".2s",
        )

        fig_category.update_layout(
            yaxis_title="Sales Amount (₹)",
            xaxis_title="Product Category",
            xaxis_tickangle=-35,
        )

        st.plotly_chart(fig_category, use_container_width=True)


if not filtered_df.empty:
    occupation_sales = (
        filtered_df.groupby("Occupation", as_index=False)["Amount"]
        .sum()
        .sort_values("Amount", ascending=False)
    )

    fig_occupation = px.bar(
        occupation_sales,
        x="Occupation",
        y="Amount",
        title="Sales Amount by Occupation",
        text_auto=".2s",
    )

    fig_occupation.update_layout(
        xaxis_title="Occupation",
        yaxis_title="Sales Amount (₹)",
        xaxis_tickangle=-35,
    )

    st.plotly_chart(fig_occupation, use_container_width=True)

st.divider()


# --------------------------------------------------
# 8. CUSTOMER SEGMENTATION
# --------------------------------------------------

st.header("👥 Customer Segmentation")

if not customer_data.empty and "Customer_Segment" in customer_data.columns:

    segment_summary = customer_data.groupby(
        "Customer_Segment", as_index=False
    ).agg(
        Customer_Count=("User_ID", "nunique"),
        Average_Total_Spending=("Total_Spending", "mean"),
        Average_Spending_Per_Record=("Average_Spending", "mean"),
        Average_Records=("Purchase_Records", "mean"),
        Average_Categories=("Categories_Purchased", "mean"),
    )

    segment_summary["Customer_Segment"] = (
        segment_summary["Customer_Segment"].astype(str)
    )

    segment_col1, segment_col2 = st.columns(2)

    with segment_col1:
        fig_segment_count = px.bar(
            segment_summary,
            x="Customer_Segment",
            y="Customer_Count",
            title="Customer Count by Segment",
            text_auto=True,
        )

        st.plotly_chart(
            fig_segment_count,
            use_container_width=True,
        )

    with segment_col2:
        fig_segment_spending = px.bar(
            segment_summary,
            x="Customer_Segment",
            y="Average_Total_Spending",
            title="Average Total Spending by Segment",
            text_auto=".2s",
        )

        fig_segment_spending.update_layout(
            yaxis_title="Average Total Spending (₹)",
        )

        st.plotly_chart(
            fig_segment_spending,
            use_container_width=True,
        )

    st.subheader("Segment Summary")

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Segment labels are generated by K-Means. The numeric labels "
        "do not indicate a ranking. Spending patterns are descriptive, "
        "not proof of future purchasing behavior."
    )

else:
    st.info(
        "Customer segmentation file was not found or does not contain "
        "the expected columns."
    )

st.divider()


# --------------------------------------------------
# 9. SALES AMOUNT PREDICTION
# --------------------------------------------------

st.header("🤖 Sales Amount Prediction")

st.write(
    "Enter customer and product details to estimate the sales amount "
    "for one dataset record using the saved Linear Regression model."
)

if prediction_model is not None:

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                sorted(df["Gender"].dropna().astype(str).unique()),
            )

            age = st.number_input(
                "Age",
                min_value=0,
                max_value=100,
                value=30,
            )

            age_group = st.selectbox(
                "Age Group",
                sorted(
                    df["Age_Group"].dropna().astype(str).unique()
                ),
            )

        with col2:
            marital_status = st.selectbox(
                "Marital Status",
                options=[0, 1],
                format_func=lambda value: (
                    "Married" if value == 1 else "Unmarried"
                ),
            )

            state = st.selectbox(
                "State",
                sorted(df["State"].dropna().astype(str).unique()),
            )

            zone = st.selectbox(
                "Zone",
                sorted(df["Zone"].dropna().astype(str).unique()),
            )

        with col3:
            occupation = st.selectbox(
                "Occupation",
                sorted(
                    df["Occupation"].dropna().astype(str).unique()
                ),
            )

            product_category = st.selectbox(
                "Product Category",
                sorted(
                    df["Product_Category"]
                    .dropna()
                    .astype(str)
                    .unique()
                ),
            )

            orders = st.number_input(
                "Orders",
                min_value=0,
                value=1,
                step=1,
            )

        predict_button = st.form_submit_button(
            "Predict Sales Amount",
            use_container_width=True,
        )

    if predict_button:

        input_data = pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Age": age,
                    "Age_Group": age_group,
                    "Marital_Status": marital_status,
                    "State": state,
                    "Zone": zone,
                    "Occupation": occupation,
                    "Product_Category": product_category,
                    "Orders": orders,
                }
            ]
        )

        try:
            prediction = float(
                prediction_model.predict(input_data)[0]
            )

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Sales Amount",
                f"₹{prediction:,.2f}",
            )

            st.caption(
                "This is a model estimate, not a guaranteed sales amount. "
                "Its reliability depends on the training data and model "
                "performance. The model was evaluated with an MAE of "
                "approximately ₹2,264 on the current test split."
            )

        except Exception as error:
            st.error(
                f"Prediction failed: {error}"
            )

else:
    st.warning(
        "The trained model file was not found. "
        "Check the models folder and the model filename."
    )

st.divider()


# --------------------------------------------------
# 10. DATA EXPLORER AND DOWNLOAD
# --------------------------------------------------

st.header("📥 Data Explorer")

st.write(
    "Review the records that match your selected sidebar filters."
)

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True,
)

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Sales Data",
    data=csv_data,
    file_name="filtered_diwali_sales.csv",
    mime="text/csv",
)

if not customer_data.empty:
    segment_csv = customer_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Segments",
        data=segment_csv,
        file_name="diwali_customer_segments.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# 11. MODEL COMPARISON
# --------------------------------------------------

st.header("📉 Machine Learning Model Comparison")

if MODEL_RESULTS_FILE.exists():

    model_results = pd.read_csv(MODEL_RESULTS_FILE)

    st.dataframe(
        model_results.round(3),
        use_container_width=True,
        hide_index=True,
    )

    if {"Model", "MAE"}.issubset(model_results.columns):

        fig_mae = px.bar(
            model_results.sort_values("MAE"),
            x="Model",
            y="MAE",
            title="Model Comparison — Mean Absolute Error",
            text_auto=".2f",
        )

        fig_mae.update_layout(
            yaxis_title="Mean Absolute Error (₹)",
        )

        st.plotly_chart(
            fig_mae,
            use_container_width=True,
        )

else:
    st.info(
        "Model comparison CSV was not found in the outputs folder."
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.caption(
    "Diwali Sales Intelligence System | Python | Pandas | "
    "Plotly | Streamlit | Scikit-learn"
)