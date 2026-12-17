@'
# AI-Powered Supply Chain Analyst

An AI-powered analytics application that enables users to explore supply chain data using natural language questions.

## Features
- CSV data extraction and transformation
- Natural language to SQL generation
- SQL validation and automatic error correction
- AI-generated business insights
- Interactive data visualization
- Sales and logistics performance analysis

## Technology Stack
Python, Pandas, SQLite, SQLAlchemy, LangChain, Groq, Streamlit and Plotly.

## Dataset
DataCo SMART Supply Chain Dataset.

## Installation
1. Download the DataCo dataset into the data folder.
2. Install dependencies: pip install -r requirements.txt
3. Create the database: python setup_db.py
4. Launch the application: streamlit run app.py
5. Enter your Groq API key.

## Data Source
DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS:
https://doi.org/10.17632/8gx2fvg2k6.5
'@ | Set-Content -Encoding utf8 README.md