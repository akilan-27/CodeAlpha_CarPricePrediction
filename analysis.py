"""Estimate historical used-car sale prices in lakh INR."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from dataset import ROOT, dataset
from evaluation import evaluate, save

# Explicit passenger-car allowlist for this snapshot, which also contains motorcycles.
MAKES = {
    "Maruti Suzuki": "ritz|sx4|ciaz|wagon r|swift|vitara brezza|s cross|alto 800|ertiga|dzire|alto k10|ignis|800|baleno|omni",
    "Toyota": "fortuner|innova|corolla altis|etios cross|etios g|etios liva|corolla|etios gd|camry|land cruiser",
    "Hyundai": "i20|grand i10|i10|eon|xcent|elantra|creta|verna",
    "Honda": "city|brio|amaze|jazz",
}
MAKE = {model: brand for brand, names in MAKES.items() for model in names.split("|")}
CAT = ["Car_Name", "make", "Fuel_Type", "Seller_Type", "Transmission"]
NUM = ["age", "Present_Price", "Kms_Driven", "Owner", "km_per_year"]


def clean(df):
    df = df.copy()
    df["Car_Name"] = df.Car_Name.str.strip().str.lower()
    df = df[df.Car_Name.isin(MAKE)].drop_duplicates().copy()
    if df.empty or df.isna().any().any() or (df.Selling_Price <= 0).any():
        raise ValueError("Expected passenger cars with positive sale prices and complete fields")
    return df


def features(df):
    x = df.copy()
    x["Car_Name"] = x.Car_Name.str.strip().str.lower()
    x["make"] = x.Car_Name.map(MAKE)
    if (x[CAT].isna().any().any() or not x.Year.between(2003, 2018).all()
            or not x.Owner.isin([0, 1, 2, 3]).all() or (x.Present_Price <= 0).any()
            or (x.Kms_Driven < 0).any()
            or not np.isfinite(x[["Kms_Driven", "Present_Price"]]).all().all()):
        raise ValueError("Check model, year, price, distance and owner count")
    x["age"] = 2018 - x.Year
    x["km_per_year"] = x.Kms_Driven / x.age.clip(lower=1)
    return x[CAT + NUM]


def candidates():
    def pipeline(estimator):
        encoder = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), CAT),
                                     ("numbers", "passthrough", NUM)])
        return make_pipeline(encoder, estimator)
    return {"Random forest": pipeline(RandomForestRegressor(n_estimators=250, random_state=42)),
            "Extra trees": pipeline(ExtraTreesRegressor(n_estimators=250, random_state=42))}


def plot(p):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    limit = max(p.observed.max(), p.predicted.max()) * 1.07
    a.plot([0, limit], [0, limit], "--", color="#9aabb8", label="Perfect estimate")
    a.scatter(p.observed, p.predicted, s=54, color="#435bb2", alpha=.8)
    a.set(xlabel="Observed price (lakh INR)", ylabel="Predicted price (lakh INR)")
    a.legend(frameon=False)
    worst = p.nlargest(6, "absolute_error").iloc[::-1]
    bars = b.barh(range(len(worst)), worst.absolute_error, color="#435bb2", height=.55)
    b.set_yticks(range(len(worst)), [f"{row.model.title()} · {row.year}" for row in worst.itertuples()])
    b.bar_label(bars, fmt="%.2f", padding=5)
    b.set_xlim(0, worst.absolute_error.max()*1.21)
    b.set_xlabel("Absolute error (lakh INR)")
    for ax, title in zip([a, b], ["Held-out car prices", "Largest prediction misses"]):
        ax.set_title(title, loc="left", weight="bold", pad=14)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    fig.savefig(ROOT / "results/prices.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate", nargs=7, metavar=("MODEL", "YEAR", "LIST_LAKH", "KM", "FUEL", "SELLER", "GEARBOX"))
    parser.add_argument("--owners", type=int, default=0)
    args = parser.parse_args()
    matplotlib.rcParams.update({"svg.hashsalt": "cars", "svg.fonttype": "none"})
    cars = clean(pd.read_csv(dataset()))
    model, cv, metrics, out = evaluate(features(cars), cars.Selling_Price, candidates())
    out["model"] = cars.Car_Name
    out["year"] = cars.Year
    save(cv, metrics, out)
    plot(out)
    if args.estimate:
        name, year, price, km, fuel, seller, gearbox = args.estimate
        sample = pd.DataFrame([dict(Car_Name=name, Year=int(year), Present_Price=float(price),
                                    Kms_Driven=float(km), Owner=args.owners, Fuel_Type=fuel,
                                    Seller_Type=seller, Transmission=gearbox)])
        for column in CAT[2:]:
            if sample[column].iat[0] not in set(cars[column]):
                parser.error(f"{column} must be one of {sorted(cars[column].unique())}")
        print(f"Historical estimate: INR {model.predict(features(sample))[0]:.2f} lakh")
