# src/custseg/make_data.py
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

def main(n=200, seed=42):
    rng = np.random.default_rng(seed)

    # Segmentos “ocultos” (para que el clustering tenga algo que descubrir):
    # 0 = Bajo ingreso, gasto moderado, compras bajas
    # 1 = Ingreso medio, gasto alto, compras frecuentes
    # 2 = Alto ingreso, gasto medio, compras medias
    seg = rng.integers(0, 3, size=n)

    annual_income = np.select(
        [seg==0, seg==1, seg==2],
        [rng.normal(25_000, 5_000, n), rng.normal(55_000, 8_000, n), rng.normal(95_000, 12_000, n)]
    ).astype(float)

    spending_score = np.select(
        [seg==0, seg==1, seg==2],
        [rng.normal(35, 10, n), rng.normal(70, 12, n), rng.normal(55, 10, n)]
    ).astype(float).clip(1, 99)

    purchase_freq = np.select(
        [seg==0, seg==1, seg==2],
        [rng.integers(1, 4, n), rng.integers(6, 12, n), rng.integers(3, 7, n)]
    ).astype(int)

    tenure_months = np.select(
        [seg==0, seg==1, seg==2],
        [rng.integers(3, 18, n), rng.integers(6, 36, n), rng.integers(12, 48, n)]
    ).astype(int)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n+1),
        "annual_income": annual_income,
        "spending_score": spending_score,
        "purchase_freq": purchase_freq,
        "tenure_months": tenure_months,
    })
    out = RAW / "customers.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Synthetic dataset saved -> {out}  shape={df.shape}")

if __name__ == "__main__":
    main()