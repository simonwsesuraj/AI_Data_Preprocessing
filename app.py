
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from backend.processing.file_handler import load_dataset
from backend.processing.data_quality import data_quality
from backend.processing.data_cleaner import data_cleaner
from backend.analytics.statistical_analysis import statistical_analysis
from backend.analytics.data_visualization import create_visualization
from backend.ml.machine_learning import run_clustering, detect_anomalies
from backend.ai.insights_service import generate_data_insights
from backend.ai.data_assistant import answer_dataset_question

from backend.ai.llm_service import generate_response

from backend.processing.data_transformer import (
    rename_column,
    remove_column,
    convert_column_type,
    create_calculated_column,
    filter_dataset,
    sort_dataset
)

from backend.reporting.export_handler import (
    dataframe_to_csv,
    dataframe_to_excel,
    generate_pdf_report
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Data Processing",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "filename" not in st.session_state:
    st.session_state.filename = None

if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None

if "cleaned_report" not in st.session_state:
    st.session_state.cleaned_report = None

if "transformed_dataset" not in st.session_state:
    st.session_state.transformed_dataset = None


# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("🤖 AI Data Processing Application")

st.write(
    "Upload, process, analyze and understand "
    "your datasets using Artificial Intelligence."
)

st.divider()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Module",
    [
        "Dashboard",
        "Upload Dataset",
        "Data Quality",
        "Data Processing",
        "Data Analysis",
        "Data Transformation",
        "Data Visualization",
        "AI Insights",
        "Machine Learning",
        "AI Data Assistant",
        "Export & Reports"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Dashboard")

    df = st.session_state.dataset

    if df is not None:

        st.success(
            f"Dataset loaded successfully: "
            f"{st.session_state.filename}"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        with col3:
            st.metric("Total Values", df.size)

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    else:

        st.info("Please upload a dataset first.")


# ==========================================
# UPLOAD DATASET
# ==========================================

elif page == "Upload Dataset":

    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            # Load dataset
            df = load_dataset(uploaded_file)

            # Validate dataset
            if df is None or df.empty:

                st.warning("The uploaded dataset is empty.")

            else:

                # Store dataset
                st.session_state.dataset = df

                st.session_state.filename = uploaded_file.name

                # Reset previous cleaning results
                st.session_state.cleaned_df = None

                st.session_state.cleaned_report = None

                st.success("Dataset uploaded successfully!")

                st.divider()

                st.subheader("Dataset Information")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Total Rows", len(df))

                with col2:
                    st.metric("Total Columns", len(df.columns))

                with col3:
                    st.metric("Total Values", df.size)

                st.divider()

                st.subheader("Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                st.subheader("Column Names")

                st.write(list(df.columns))

        except Exception as error:

            st.error(f"Dataset upload failed: {error}")


# ==========================================
# DATA QUALITY
# ==========================================

elif page == "Data Quality":

    st.header("Data Quality Analysis")

    df = st.session_state.dataset

    if df is not None:

        try:

            report = data_quality(df)

            # Quality metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Total Rows",
                    report["total_rows"]
                )

            with col2:
                st.metric(
                    "Total Columns",
                    report["total_columns"]
                )

            with col3:
                st.metric(
                    "Missing Values",
                    report["total_values"]
                )

            with col4:
                st.metric(
                    "Duplicate Rows",
                    report["duplicate_rows"]
                )

            st.divider()

            # Column information
            st.subheader("Column Information")

            st.dataframe(
                report["column_report"],
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # Missing value analysis
            st.subheader("Missing Value Analysis")

            missing_data = report["missing_values"]

            missing_data = missing_data[missing_data > 0]

            if len(missing_data) > 0:

                st.warning("Missing values detected.")

                st.bar_chart(missing_data)

            else:

                st.success("No missing values found!")

            st.divider()

            # Duplicate record analysis
            st.subheader("Duplicate Record Analysis")

            if report["duplicate_rows"] > 0:

                st.warning(
                    f'{report["duplicate_rows"]} duplicate rows found.'
                )

                duplicate = df[df.duplicated()]

                st.dataframe(
                    duplicate,
                    use_container_width=True
                )

            else:

                st.success("No duplicate records found!")

            st.divider()

            # Empty column analysis
            st.subheader("Empty Column Analysis")

            if report["empty_columns"]:

                st.warning(
                    "Completely empty columns detected."
                )

                st.write(report["empty_columns"])

            else:

                st.success(
                    "No completely empty columns found!"
                )

        except Exception as error:

            st.error(f"Data quality analysis failed: {error}")

    else:

        st.warning("Please upload the dataset first.")


# ==========================================
# DATA PROCESSING
# ==========================================

elif page == "Data Processing":

    st.header("Data Cleaning")

    df = st.session_state.dataset

    if df is not None:

        st.subheader("Original Dataset")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.divider()

        # Cleaning operations
        st.subheader("Select Cleaning Operations")

        remove_duplicate_rows = st.checkbox(
            "Remove duplicate rows"
        )

        remove_empty_columns = st.checkbox(
            "Remove completely empty columns"
        )

        st.divider()

        # Numerical missing values
        st.subheader("Numerical Missing Values")

        numeric_strategy = st.selectbox(
            "Select numerical cleaning method",
            ["None", "Mean", "Median", "Mode"]
        )

        st.divider()

        # Text missing values
        st.subheader("Text Missing Values")

        text_strategy = st.selectbox(
            "Select text cleaning method",
            ["None", "Mode", "Custom"]
        )

        custom_text = "Unknown"

        if text_strategy == "Custom":

            custom_text = st.text_input(
                "Enter replacement text",
                value="Unknown"
            )

        st.divider()

        # Missing row removal
        remove_missing_rows = st.checkbox(
            "Remove remaining rows containing missing values"
        )

        st.divider()

        # Start cleaning
        if st.button(
            "Start Data Cleaning",
            type="primary"
        ):

            try:

                cleaned_df, cleaned_report = data_cleaner(
                    df,
                    remove_missing_rows=remove_missing_rows,
                    remove_empty_columns=remove_empty_columns,
                    remove_duplicate_rows=remove_duplicate_rows,
                    numeric_strategy=numeric_strategy,
                    text_strategy=text_strategy,
                    custom_text=custom_text
                )

                # Store cleaning results
                st.session_state.cleaned_df = cleaned_df

                st.session_state.cleaned_report = cleaned_report

                st.success(
                    "Data cleaning completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Data cleaning failed: {error}"
                )

        # Display cleaning results
        cleaned_df = st.session_state.cleaned_df

        report = st.session_state.cleaned_report

        if cleaned_df is not None and report is not None:

            st.divider()

            st.subheader("Cleaning Report")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Original Rows",
                    report["Original Rows"]
                )

            with col2:

                st.metric(
                    "Final Rows",
                    report["Final Rows"]
                )

            with col3:

                st.metric(
                    "Remaining Missing Values",
                    report["Remaining Missing Values"]
                )

            st.divider()

            st.subheader("Operation Summary")

            st.json(report)

            st.divider()

            st.subheader("Cleaned Dataset")

            st.dataframe(
                cleaned_df,
                use_container_width=True
            )

            # Download cleaned dataset
            csv_data = cleaned_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Cleaned CSV",
                data=csv_data,
                file_name="cleaned_df.csv",
                mime="text/csv"
            )

    else:

        st.warning("Please upload the dataset first.")


# ==========================================
# DATA ANALYSIS
# ==========================================

elif page == "Data Analysis":

    st.header("Data Analysis")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        st.info("Analyzing cleaned dataset")
    else:
        df = st.session_state.dataset

    if df is not None:

        report = statistical_analysis(df)

        #nummerical analysis
        st.subheader("Numerical Analysis")

        if not report["numerical_summary"].empty:
            st.dataframe(report["numerical_summary"].round(2),use_container_width=True)
        else:
            st.info("No Numerical data found")

        st.divider()

        #correlation analysis
        st.subheader("Correlation Analysis")

        if not report["correlation"].empty:
            st.dataframe(report["correlation"].round(2),use_container_width=True)
        else:
            st.info("At leas two numerical columns are required for correlation analysis. ")

        st.divider()

        #Categorical Analysis
        st.subheader("Categorical Analysis")
        if  report["categorical_summary"]:
            for column,values in report["categorical_summary"].items():
                st.write(f"Column:{column}")
                st.dataframe(values.rename("Count"),use_container_width=True)
        else:
            st.info("No categorical values found")
    else:
        st.info("Please upload the dataset first")

#========================================
#Data Visualization
#========================================


elif page == "Data Visualization":

    st.header("Interactive Data Visualization")

    # Use cleaned data if available
    if st.session_state.cleaned_df is not None:

        df = st.session_state.cleaned_df

        st.info("Using cleaned dataset.")

    else:

        df = st.session_state.dataset

    if df is not None:

        st.subheader("Select Chart Configuration")

        # Chart selection
        chart_type = st.selectbox(
            "Choose Chart Type",
            [
                "Bar Chart",
                "Line Chart",
                "Pie Chart",
                "Histogram",
                "Scatter Plot",
                "Box Plot",
                "Correlation Heatmap"
            ]
        )

        # Numerical columns
        numeric_columns = list(
            df.select_dtypes(include="number").columns
        )

        # All columns
        all_columns = list(df.columns)

        x_column = None
        y_column = None

        # --------------------------------
        # CHART OPTIONS
        # --------------------------------

        if chart_type in ["Bar Chart", "Pie Chart"]:

            x_column = st.selectbox(
                "Select Category / X Column",
                all_columns
            )

            if chart_type == "Bar Chart":

                y_options = ["None"] + numeric_columns

                y_column = st.selectbox(
                    "Select Numerical Y Column (Optional)",
                    y_options
                )

                if y_column == "None":

                    y_column = None

        elif chart_type in [
            "Line Chart",
            "Scatter Plot"
        ]:

            if len(numeric_columns) >= 2:

                col1, col2 = st.columns(2)

                with col1:

                    x_column = st.selectbox(
                        "Select X Column",
                        numeric_columns
                    )

                with col2:

                    y_options = [
                        column
                        for column in numeric_columns
                        if column != x_column
                    ]

                    y_column = st.selectbox(
                        "Select Y Column",
                        y_options
                    )

            else:

                st.warning(
                    "This chart requires at least two numerical columns."
                )

        elif chart_type == "Histogram":

            if numeric_columns:

                x_column = st.selectbox(
                    "Select Numerical Column",
                    numeric_columns
                )

                bins = st.slider(
                    "Number of Bins",
                    min_value=5,
                    max_value=50,
                    value=20
                )

            else:

                st.warning(
                    "No numerical columns are available."
                )

        elif chart_type == "Box Plot":

            if numeric_columns:

                y_column = st.selectbox(
                    "Select Numerical Column",
                    numeric_columns
                )

                category_options = ["None"] + all_columns

                x_column = st.selectbox(
                    "Select Category Column (Optional)",
                    category_options
                )

                if x_column == "None":

                    x_column = None

            else:

                st.warning(
                    "No numerical columns are available."
                )

        # --------------------------------
        # GENERATE CHART
        # --------------------------------

        if st.button(
            "Generate Visualization",
            type="primary"
        ):

            try:

                if chart_type == "Correlation Heatmap":

                    fig = create_visualization(
                        df,
                        chart_type
                    )

                elif chart_type == "Histogram":

                    fig = create_visualization(
                        df,
                        chart_type,
                        x_column=x_column,
                        bins=bins
                    )

                else:

                    fig = create_visualization(
                        df,
                        chart_type,
                        x_column=x_column,
                        y_column=y_column
                    )

                st.subheader("Visualization Result")

                st.pyplot(fig)

                import matplotlib.pyplot as plt

                plt.close(fig)

            except Exception as error:

                st.error(
                    f"Unable to generate chart: {error}"
                )

    else:

        st.warning(
            "Please upload a dataset first."
        )
# ==========================================
# AI INSIGHTS
# ==========================================


elif page == "AI Insights":

    st.title("AI Data Insights")

    st.write(
        "Generate AI-powered explanations from your dataset."
    )

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
    else:
        df = st.session_state.dataset

    if df is None:

        st.warning("Please upload a dataset first.")

    else:

        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.divider()

        st.subheader("Generate AI Insights")

        st.write(
            "The AI will analyze calculated statistics "
            "and explain the important findings."
        )

        if st.button("Generate Data Insights"):

            with st.spinner(
                "Analyzing dataset and generating insights..."
            ):

                try:

                    insights = generate_data_insights(df)

                    st.success(
                        "AI analysis completed successfully!"
                    )

                    st.subheader("AI Analysis Report")

                    st.markdown(insights)

                except Exception as error:

                    st.error(
                        f"Unable to generate insights: {error}"
                    )


                
                

#========================================================
#Machine Learning
#========================================================


elif page == "Machine Learning":

    st.title("Machine Learning")

    # Use cleaned data when available
    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
    else:
        df = st.session_state.dataset

    if df is None:
        st.warning("Please upload a dataset first.")

    else:

        numeric_columns = list(
            df.select_dtypes(include="number").columns
        )

        if not numeric_columns:
            st.warning(
                "No numerical columns found in this dataset."
            )

        else:

            tab1, tab2 = st.tabs([
                "K-Means Clustering",
                "Anomaly Detection"
            ])

            # --------------------------------
            # TAB 1: K-MEANS CLUSTERING
            # --------------------------------

            with tab1:

                st.subheader("Customer/Data Clustering")

                selected_columns = st.multiselect(
                    "Select numerical features",
                    numeric_columns,
                    default=numeric_columns[:2]
                )

                if len(df) >= 2:
                  

                    max_clusters = min(10, len(df))

                    n_clusters = st.slider(
                        "Number of clusters",
                        min_value=2,
                        max_value=max_clusters,
                        value=min(3, max_clusters)
                    )

                    if st.button("Run Clustering"):

                        try:

                            results, score, counts = (
                                run_clustering(
                                    df,
                                    selected_columns,
                                    n_clusters
                                )
                            )

                            st.success(
                                "Clustering completed!"
                            )

                            col1, col2 = st.columns(2)

                            with col1:
                                st.metric(
                                    "Records Analyzed",
                                    len(results)
                                )

                            with col2:
                                st.metric(
                                    "Clusters Created",
                                    len(counts)
                                )

                            if score is not None:
                                st.metric(
                                    "Silhouette Score",
                                    round(score, 3)
                                )

                            st.subheader("Cluster Distribution")

                            st.bar_chart(counts)

                            st.subheader("Cluster Results")

                            st.dataframe(
                                results,
                                use_container_width=True
                            )

                            if len(selected_columns) >= 2:

                                st.subheader(
                                    "Cluster Visualization"
                                )

                            fig, ax = plt.subplots(figsize=(10, 6))

                            for cluster, group in results.groupby("Cluster"):

                                ax.scatter(
                                    group[selected_columns[0]],
                                    group[selected_columns[1]],
                                    label=f"Cluster {cluster}",
                                    alpha=0.7
                                )

                            ax.set_xlabel(selected_columns[0])
                            ax.set_ylabel(selected_columns[1])
                            ax.set_title("K-Means Cluster Visualization")
                            ax.legend(title="Clusters")
                            ax.grid(True)

                            st.pyplot(fig)

                            plt.close(fig)

                        except Exception as error:
                            st.error(str(error))

                else:
                    st.warning(
                        "At least two dataset rows are required."
                    )

            # --------------------------------
            # TAB 2: ANOMALY DETECTION
            # --------------------------------

            with tab2:

                st.subheader("Anomaly Detection")

                selected_anomaly_columns = st.multiselect(
                    "Select numerical features",
                    numeric_columns,
                    default=numeric_columns
                )

                contamination = st.slider(
                    "Expected anomaly proportion",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.05,
                    step=0.01
                )

                if st.button("Detect Anomalies"):

                    try:

                        results = detect_anomalies(
                            df,
                            selected_anomaly_columns,
                            contamination
                        )

                        anomaly_counts = (
                            results["Anomaly Status"]
                            .value_counts()
                        )

                        anomaly_count = int(
                            (results["Anomaly Status"] == "Anomaly")
                            .sum()
                        )

                        normal_count = int(
                            (results["Anomaly Status"] == "Normal")
                            .sum()
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Rows Analyzed",
                            len(results)
                        )

                        col2.metric(
                            "Normal Records",
                            normal_count
                        )

                        col3.metric(
                            "Anomalies",
                            anomaly_count
                        )

                        st.subheader("Detection Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        st.subheader("Anomaly Distribution")

                        st.bar_chart(anomaly_counts)

                    except Exception as error:
                        st.error(str(error))



elif page == "AI Data Assistant":

    st.title("AI Data Assistant")

    st.write(
        "Ask questions about your uploaded dataset."
    )

    # Select the dataset
    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
    else:
        df = st.session_state.dataset

    if df is None:

        st.warning("Please upload a dataset first.")

    else:

        # Initialize chat history
        if "assistant_messages" not in st.session_state:
            st.session_state.assistant_messages = []

        # Dataset information
        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.divider()

        # Clear chat button
        if st.button("Clear Conversation"):

            st.session_state.assistant_messages = []

            st.rerun()

        # Display previous messages
        for message in st.session_state.assistant_messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        # User input
        user_question = st.chat_input(
            "Ask something about your dataset..."
        )

        if user_question:

            # Display user question
            st.session_state.assistant_messages.append({
                "role": "user",
                "content": user_question
            })

            with st.chat_message("user"):
                st.markdown(user_question)

            # Get previous conversation
            previous_history = (
                st.session_state.assistant_messages[:-1]
            )

            # Generate AI response
            with st.chat_message("assistant"):

                with st.spinner("Analyzing your question..."):

                    try:

                        answer = answer_dataset_question(
                            df,
                            user_question,
                            previous_history
                        )

                        st.markdown(answer)

                        st.session_state.assistant_messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as error:

                        st.error(
                            f"Unable to answer: {error}"
                        )


#===============================
#Data Transformation
#===============================

elif page == "Data Transformation":

    st.title("Data Transformation")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
    else:
        df = st.session_state.dataset

    if df is None:

        st.warning("Please upload a dataset first.")

    else:

        st.subheader("Original Dataset")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Rename / Remove",
            "Convert Type",
            "Calculated Column",
            "Filter",
            "Sort"
        ])

        # TAB 1: RENAME / REMOVE

        with tab1:

            st.subheader("Column Management")

            operation = st.radio(
                "Select Operation",
                ["Rename Column", "Remove Column"]
            )

            selected_column = st.selectbox(
                "Select Column",
                list(df.columns),
                key="management_column"
            )

            if operation == "Rename Column":

                new_name = st.text_input(
                    "New Column Name"
                )

                if st.button("Rename"):

                    try:

                        updated_df = rename_column(
                            df,
                            selected_column,
                            new_name
                        )

                        st.session_state.transformed_dataset = updated_df

                        st.success("Column renamed successfully.")

                    except Exception as error:
                        st.error(str(error))

            else:

                if st.button("Remove Column"):

                    try:

                        updated_df = remove_column(
                            df,
                            selected_column
                        )

                        st.session_state.transformed_dataset = updated_df

                        st.success("Column removed successfully.")

                    except Exception as error:
                        st.error(str(error))

        # TAB 2: DATA TYPE CONVERSION

        with tab2:

            st.subheader("Convert Data Type")

            selected_column = st.selectbox(
                "Select Column",
                list(df.columns),
                key="type_column"
            )

            data_type = st.selectbox(
                "Select New Data Type",
                ["Integer", "Float", "String", "DateTime"]
            )

            if st.button("Convert Data Type"):

                try:

                    updated_df = convert_column_type(
                        df,
                        selected_column,
                        data_type
                    )

                    st.session_state.transformed_dataset = updated_df

                    st.success("Data type converted successfully.")

                except Exception as error:
                    st.error(str(error))

        # TAB 3: CALCULATED COLUMN

        with tab3:

            st.subheader("Create Calculated Column")

            numeric_columns = list(
                df.select_dtypes(include="number").columns
            )

            if numeric_columns:

                new_column = st.text_input(
                    "New Column Name",
                    key="calculated_name"
                )

                column1 = st.selectbox(
                    "First Column",
                    numeric_columns,
                    key="calculated_column1"
                )

                operation = st.selectbox(
                    "Operation",
                    [
                        "Add",
                        "Subtract",
                        "Multiply",
                        "Divide",
                        "Add Constant"
                    ]
                )

                column2 = None
                constant = None

                if operation == "Add Constant":

                    constant = st.number_input(
                        "Enter Constant",
                        value=0.0
                    )

                else:

                    column2 = st.selectbox(
                        "Second Column",
                        numeric_columns,
                        key="calculated_column2"
                    )

                if st.button("Create Column"):

                    try:

                        updated_df = create_calculated_column(
                            df,
                            new_column,
                            column1,
                            operation,
                            column2,
                            constant
                        )

                        st.session_state.transformed_dataset = updated_df

                        st.success("New column created successfully.")

                    except Exception as error:
                        st.error(str(error))

            else:

                st.warning("No numerical columns available.")

        # TAB 4: FILTER

        with tab4:

            st.subheader("Filter Records")

            selected_column = st.selectbox(
                "Select Column",
                list(df.columns),
                key="filter_column"
            )

            condition = st.selectbox(
                "Condition",
                [
                    "Equals",
                    "Not Equals",
                    "Greater Than",
                    "Less Than",
                    "Contains"
                ]
            )

            value = st.text_input(
                "Filter Value"
            )

            if st.button("Apply Filter"):

                try:

                    column_is_numeric = pd.api.types.is_numeric_dtype(
                        df[selected_column]
                    )

                    if condition in ["Greater Than", "Less Than"]:

                        if not column_is_numeric:
                            raise ValueError(
                                "Select a numerical column for this condition."
                            )

                        filter_value = float(value)

                    elif column_is_numeric:

                        filter_value = float(value)

                    else:

                        filter_value = value

                    updated_df = filter_dataset(
                        df,
                        selected_column,
                        condition,
                        filter_value
                    )

                    st.session_state.transformed_dataset = updated_df

                    st.success(
                        f"Filter applied. {len(updated_df)} rows found."
                    )

                except Exception as error:
                    st.error(str(error))

        # TAB 5: SORT

        with tab5:

            st.subheader("Sort Records")

            selected_column = st.selectbox(
                "Select Column",
                list(df.columns),
                key="sort_column"
            )

            order = st.radio(
                "Sort Order",
                ["Ascending", "Descending"]
            )

            if st.button("Sort Dataset"):

                updated_df = sort_dataset(
                    df,
                    selected_column,
                    ascending=(order == "Ascending")
                )

                st.session_state.transformed_dataset = updated_df

                st.success("Dataset sorted successfully.")

        # DISPLAY TRANSFORMED DATA

        if st.session_state.transformed_dataset is not None:

            st.divider()

            st.subheader("Transformed Dataset")

            st.dataframe(
                st.session_state.transformed_dataset,
                use_container_width=True
            )


#=========================================
#Export & Reports
#=========================================

elif page == "Export & Reports":

    st.title("Export & Reports")

    st.write(
        "Download your original, cleaned or transformed dataset."
    )

    # Collect available datasets
    available_datasets = {}

    if st.session_state.dataset is not None:
        available_datasets["Original Dataset"] = (
            st.session_state.dataset
        )

    if st.session_state.cleaned_df is not None:
        available_datasets["Cleaned Dataset"] = (
            st.session_state.cleaned_df
        )

    if st.session_state.transformed_dataset is not None:
        available_datasets["Transformed Dataset"] = (
            st.session_state.transformed_dataset
        )

    if not available_datasets:

        st.warning("Please upload a dataset first.")

    else:

        selected_name = st.selectbox(
            "Select Dataset",
            list(available_datasets.keys())
        )

        export_df = available_datasets[selected_name]

        st.subheader("Dataset Preview")

        st.dataframe(
            export_df.head(10),
            use_container_width=True
        )

        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", len(export_df))
        col2.metric("Columns", len(export_df.columns))
        col3.metric(
            "Missing Values",
            int(export_df.isnull().sum().sum())
        )

        st.divider()

        st.subheader("Download Dataset")

        csv_data = dataframe_to_csv(export_df)

        excel_data = dataframe_to_excel(export_df)

        pdf_data = generate_pdf_report(export_df)

        col1, col2, col3 = st.columns(3)

        with col1:

            st.download_button(
                label="Download CSV",
                data=csv_data,
                file_name="processed_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col2:

            st.download_button(
                label="Download Excel",
                data=excel_data,
                file_name="processed_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

        with col3:

            st.download_button(
                label="Download PDF Report",
                data=pdf_data,
                file_name="data_processing_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
