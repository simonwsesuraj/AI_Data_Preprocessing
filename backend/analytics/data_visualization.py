
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def create_visualization(
    df,
    chart_type,
    x_column=None,
    y_column=None,
    bins=20
):

    # Create a copy
    data = df.copy()

    # Set chart style
    sns.set_theme(style="whitegrid")

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))

    # --------------------------------
    # 1. BAR CHART
    # --------------------------------

    if chart_type == "Bar Chart":

        if y_column:

            chart_data = data[[x_column, y_column]].dropna()

            summary = (
                chart_data.groupby(x_column)[y_column]
                .mean()
                .sort_values(ascending=False)
                .head(20)
            )

            sns.barplot(
                x=summary.index,
                y=summary.values,
                ax=ax
            )

            ax.set_ylabel(f"Average {y_column}")

        else:

            counts = data[x_column].value_counts().head(20)

            sns.barplot(
                x=counts.index.astype(str),
                y=counts.values,
                ax=ax
            )

            ax.set_ylabel("Count")

        ax.set_xlabel(x_column)
        ax.tick_params(axis="x", rotation=45)

    # --------------------------------
    # 2. LINE CHART
    # --------------------------------

    elif chart_type == "Line Chart":

        chart_data = data[[x_column, y_column]].dropna()

        chart_data = chart_data.sort_values(x_column)

        sns.lineplot(
            data=chart_data,
            x=x_column,
            y=y_column,
            marker="o",
            ax=ax
        )

        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)

    # --------------------------------
    # 3. PIE CHART
    # --------------------------------

    elif chart_type == "Pie Chart":

        counts = data[x_column].value_counts().head(10)

        ax.pie(
            counts.values,
            labels=counts.index.astype(str),
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title(f"{x_column} Distribution")

    # --------------------------------
    # 4. HISTOGRAM
    # --------------------------------

    elif chart_type == "Histogram":

        sns.histplot(
            data=data,
            x=x_column,
            bins=bins,
            kde=True,
            ax=ax
        )

        ax.set_xlabel(x_column)
        ax.set_ylabel("Frequency")

    # --------------------------------
    # 5. SCATTER PLOT
    # --------------------------------

    elif chart_type == "Scatter Plot":

        chart_data = data[[x_column, y_column]].dropna()

        sns.scatterplot(
            data=chart_data,
            x=x_column,
            y=y_column,
            ax=ax
        )

        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)

    # --------------------------------
    # 6. BOX PLOT
    # --------------------------------

    elif chart_type == "Box Plot":

        if x_column:

            sns.boxplot(
                data=data,
                x=x_column,
                y=y_column,
                ax=ax
            )

            ax.tick_params(axis="x", rotation=45)

        else:

            sns.boxplot(
                data=data,
                y=y_column,
                ax=ax
            )

        ax.set_ylabel(y_column)

    # --------------------------------
    # 7. CORRELATION HEATMAP
    # --------------------------------

    elif chart_type == "Correlation Heatmap":

        numeric_data = data.select_dtypes(
            include="number"
        )

        if len(numeric_data.columns) < 2:

            plt.close(fig)

            raise ValueError(
                "At least two numerical columns are required."
            )

        correlation = numeric_data.corr()

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax
        )

        ax.set_title("Correlation Heatmap")

    else:

        plt.close(fig)

        raise ValueError("Invalid chart type.")

    # Adjust chart layout
    fig.tight_layout()

    return fig