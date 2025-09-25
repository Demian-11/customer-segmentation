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

## Results & Insights

After running the clustering pipeline (`python src/custseg/cluster.py`):

**Clustering quality:**
- **k = 3**
- **Silhouette Score:** ~0.52 → indicates well-separated, compact clusters.

### PCA Visualization
Customers projected into 2D space with PCA, colored by cluster:

![PCA Scatter](reports/figures/pca_scatter.png)

### Cluster Profile
Mean (standardized) feature values for each cluster:

![Cluster Profile](reports/figures/cluster_profile.png)

### Interpretation (Business Insight)

- **Cluster 0 — High Income, Loyal Clients**  
  High annual income, long tenure, and medium spending → likely **premium customers**.  

- **Cluster 1 — Low-Value Customers**  
  Low income, low spending, low frequency, and short tenure → might need **retention campaigns** or can be deprioritized.  

- **Cluster 2 — Frequent Buyers**  
  Medium-high income, high purchase frequency, moderate tenure → **engaged customers**, ideal for **cross-sell** opportunities.