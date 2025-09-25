# Customer Segmentation — Clustering & Profiling

**Tech stack:** Python, Pandas, scikit-learn, Matplotlib

This project demonstrates an **end-to-end pipeline for customer segmentation** using unsupervised learning.  
The goal is to group customers based on their income, spending behavior, purchase frequency, and tenure — then profile each segment visually.

## Project Structure
```bash
customer-segmentation/
├── data/
│   ├── raw/              # input CSVs (synthetic customers)
│   └── processed/        # clustered dataset (generated)
├── reports/
│   └── figures/          # saved visualizations
├── src/custseg/
│   ├── make_data.py      # synthetic dataset generator
│   └── (cluster.py)      # coming soon: clustering pipeline
└── requirements.txt
```

## Quickstart

#### 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

#### 2. Install dependencies
pip install -r requirements.txt

#### 3. Generate synthetic customer dataset
python src/custseg/make_data.py
head -n 5 data/raw/customers.csv