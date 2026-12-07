# AI Data Processing

An AI-powered data processing and analysis application built using **Python, Streamlit, Pandas, Scikit-learn, and Groq LLM API**.

The application allows users to upload datasets, inspect data quality, clean and transform data, perform statistical analysis, generate interactive visualizations, apply machine learning algorithms, and obtain AI-powered insights through a conversational assistant.

## 🚀 Features

### 1. Dataset Upload
- Upload CSV and Excel files.
- Preview uploaded datasets.
- Inspect rows, columns, and data types.

### 2. Data Quality Analysis
- Identify missing values.
- Detect duplicate records.
- Identify empty columns.
- Generate column-level data quality reports.

### 3. Data Cleaning
- Remove duplicate records.
- Remove empty columns.
- Handle missing numerical values using Mean, Median, or Zero.
- Handle missing categorical values using Mode or custom values.
- Remove rows containing missing values.

### 4. Statistical Data Analysis
- Generate descriptive statistics.
- Calculate mean, median, mode, variance, and skewness.
- Analyse numerical correlations.
- Examine categorical value distributions.

### 5. Interactive Data Visualization
- Bar charts
- Line charts
- Pie charts
- Histograms
- Scatter plots
- Box plots
- Correlation heatmaps

### 6. Machine Learning
- K-Means clustering for grouping similar records.
- Isolation Forest for anomaly detection.
- StandardScaler for numerical feature scaling.
- Silhouette score for clustering evaluation.

### 7. AI-Powered Data Insights
- Generate dataset summaries using an LLM.
- Identify interesting patterns in numerical and categorical data.
- Receive AI-generated explanations of dataset statistics.

### 8. AI Data Assistant
- Ask questions about uploaded datasets.
- Receive conversational AI responses.
- Use dataset context to understand analytical results.

### 9. Data Transformation
- Rename columns.
- Remove columns.
- Convert column data types.
- Create calculated columns.
- Perform arithmetic operations.
- Filter records.
- Sort datasets.

### 10. Export and Reporting
- Download datasets in CSV format.
- Export datasets to Excel.
- Generate PDF reports containing dataset information, numerical statistics, categorical summaries, and sample records.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application framework |
| Pandas | Data processing and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Groq API | LLM-powered AI features |
| OpenPyXL | Excel file processing |
| ReportLab | PDF report generation |
| Python-dotenv | Environment variable management |

## 📁 Project Structure

```text
AI_Data_Processing/
│
├── backend/
│   ├── processing/
│   │   ├── file_handler.py
│   │   ├── data_quality.py
│   │   ├── data_cleaner.py
│   │   └── data_transformer.py
│   │
│   ├── analytics/
│   │   ├── statistical_analysis.py
│   │   └── data_visualization.py
│   │
│   ├── ml/
│   │   └── machine_learning.py
│   │
│   ├── ai/
│   │   ├── llm_service.py
│   │   ├── insights_service.py
│   │   └── data_assistant.py
│   │
│   └── reporting/
│       └── export_handler.py
│
├── data/
├── utils/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12 or later (use a compatible Python version for your installed packages).
- Git.
- A Groq API key for AI features.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI_Data_Processing.git
```

### 2. Navigate to the project directory

```bash
cd AI_Data_Processing
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/

Never upload your `.env` file or expose your API key publicly.

### 7. Run the application

```bash
streamlit run app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

## 🧪 Sample Dataset

You can test the application using your own CSV or Excel datasets.

Recommended sample columns:

```csv
Name,Age,Department,Marks
Arun,21,Computer Science,85
Kumar,22,Commerce,75
Priya,20,Computer Science,92
Ravi,23,Mathematics,68
Divya,21,Commerce,88
```

## ☁️ Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Open https://share.streamlit.io/
3. Connect your GitHub repository.
4. Select `app.py` as the main application file.
5. Configure `GROQ_API_KEY` in the application's Secrets settings.
6. Deploy the application.

## 🔐 Security and Privacy

- API keys should be stored in environment variables or deployment secrets.
- Do not commit `.env` files or confidential datasets.
- AI-generated insights depend on the information supplied to the LLM.
- Review dataset privacy before sending information to external AI services.
- Uploaded datasets are currently managed using Streamlit session state; persistent storage is not yet implemented.

## 🔮 Future Enhancements

- User authentication and role-based access.
- Persistent dataset storage.
- Support for additional file formats.
- Advanced machine learning models.
- Automated data quality recommendations.
- Local LLM integration using Ollama.
- Configurable LLM provider support.
- Advanced AI-assisted data transformation.
- Scheduled data processing and reporting.
- Background processing for large datasets.



## Screen Shots

![Image 1](images/img1.png)
![Image 2](images/img2.png)
![Image 3](images/img3.png)
![Image 4](images/img4.png)