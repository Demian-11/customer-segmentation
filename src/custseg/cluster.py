# src/custseg/cluster.py
"""
Clustering de clientes (K-Means) + profiling y visualizaciones.

Entrada:
- data/raw/customers.csv (generado por make_data.py)

Salidas:
- data/processed/clustered_customers.csv  (agrega columna 'cluster')
- reports/metrics.json                     (silhouette_score, k)
- reports/figures/pca_scatter.png          (PCA 2D coloreado por cluster)
- reports/figures/cluster_profile.png      (barras: promedio de features por cluster)
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "customers.csv"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics.json"

PROC.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def load_df() -> pd.DataFrame:
    if not RAW.exists():
        raise FileNotFoundError(f"No encuentro {RAW}. Corre primero src/custseg/make_data.py")
    df = pd.read_csv(RAW)
    return df


def select_features(df: pd.DataFrame):
    
    Xdf = df.select_dtypes(include=[np.number]).copy()
    for col in ["customer_id", "id"]:
        if col in Xdf.columns:
            Xdf = Xdf.drop(columns=[col])
    if Xdf.shape[1] == 0:
        raise ValueError("No hay columnas numéricas (features) para clusterizar.")
    return Xdf


def fit_kmeans(X: np.ndarray, k: int = 3, seed: int = 42):
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    return km, labels


def plot_pca_scatter(X_scaled: np.ndarray, labels: np.ndarray, out_path: Path):
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(X_scaled)
    plt.figure()
    
    plt.scatter(comps[:, 0], comps[:, 1], c=labels)
    plt.title("PCA (2D) — Clusters")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_cluster_profile(df_feats: pd.DataFrame, labels: np.ndarray, out_path: Path):
    prof = df_feats.copy()
    prof["cluster"] = labels
    means = prof.groupby("cluster").mean().T  # filas = features, cols = clusters

    plt.figure()
    
    idx = np.arange(len(means.index))
    width = 0.8 / max(1, len(means.columns))  # ancho por cluster
    for j, c in enumerate(means.columns):
        plt.bar(idx + j * width, means[c].values, width=width, label=f"cluster {c}")
    plt.xticks(idx + width * (len(means.columns) - 1) / 2, means.index, rotation=30, ha="right")
    plt.title("Cluster Profile — Mean Feature Values")
    plt.ylabel("Mean (standardized)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main(k: int = 3):
    print(f"[INFO] Cargando datos desde: {RAW}")
    df = load_df()

    # 1) Selección y escalado de features
    Xdf = select_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(Xdf.values)

    # 2) K-Means
    print(f"[INFO] Entrenando K-Means con k={k} ...")
    km, labels = fit_kmeans(X_scaled, k=k)

    # 3) Métrica de calidad (silhouette)
    sil = None
    if len(np.unique(labels)) > 1:
        sil = float(silhouette_score(X_scaled, labels))
    print(f"[INFO] Silhouette score: {sil}")

    # 4) Guardar dataset clusterizado
    out_csv = PROC / "clustered_customers.csv"
    df_out = df.copy()
    df_out["cluster"] = labels
    df_out.to_csv(out_csv, index=False)
    print(f"[OK] Guardado: {out_csv}")

    # 5) Gráficas
    p_pca = FIGS / "pca_scatter.png"
    p_prof = FIGS / "cluster_profile.png"
    plot_pca_scatter(X_scaled, labels, p_pca)
    plot_cluster_profile(pd.DataFrame(X_scaled, columns=Xdf.columns), labels, p_prof)
    print(f"[OK] Figuras: {p_pca.name}, {p_prof.name} en {FIGS}")

    # 6) Métricas a JSON
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS, "w") as f:
        json.dump({"k": int(k), "silhouette": sil}, f, indent=2)
    print(f"[OK] Métricas: {METRICS}")


if __name__ == "__main__":
    main(k=3)