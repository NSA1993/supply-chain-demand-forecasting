"""Educational demand forecasting prototype using entirely synthetic data.

Run: python forecast.py
No external services, credentials, or operational datasets are required.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FEATURES = ["sku_number", "month_sin", "month_cos", "lag_1", "lag_3", "lag_12", "mean_3"]
SEED = 42

def generate_data(seed=SEED):
    """Create 48 monthly observations for 12 fictitious inventory items."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2022-01-01", periods=48, freq="MS")
    rows = []
    for i in range(1, 13):
        base = rng.uniform(35, 180)
        trend = rng.uniform(-0.1, 1.4)
        amplitude = rng.uniform(0.08, 0.30)
        phase = rng.uniform(0, 2 * np.pi)
        for t, month in enumerate(months):
            season = base * amplitude * np.sin(2*np.pi*t/12 + phase)
            noise = rng.normal(0, base * .09)
            spike = rng.uniform(15, 55) if rng.random() < .04 else 0
            demand = max(0, int(round(base + trend*t + season + noise + spike)))
            rows.append((f"SKU-{i:02d}", i, month, demand))
    return pd.DataFrame(rows, columns=["sku", "sku_number", "month", "demand"])

def make_features(data):
    """Historical predictors use only observations before the target month."""
    out = data.sort_values(["sku", "month"]).copy()
    grouped = out.groupby("sku")["demand"]
    for lag in (1,3,12):
        out[f"lag_{lag}"] = grouped.shift(lag)
    out["mean_3"] = grouped.transform(lambda s: s.shift(1).rolling(3).mean())
    out["month_sin"] = np.sin(2*np.pi*out["month"].dt.month/12)
    out["month_cos"] = np.cos(2*np.pi*out["month"].dt.month/12)
    return out.dropna(subset=FEATURES).reset_index(drop=True)

def metrics(actual, predicted):
    """WAPE is undefined when the sum of actual demand is zero."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    denominator = np.abs(actual).sum()
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "WAPE_percent": float(100 * np.abs(actual-predicted).sum()/denominator) if denominator else None}

def evaluate(data, holdout_months=6):
    """One-month-ahead rolling evaluation with a fixed, pre-holdout model."""
    features = make_features(data)
    dates = sorted(features["month"].unique())
    cutoff = dates[-holdout_months]
    train = features[features["month"] < cutoff].copy()
    test = features[features["month"] >= cutoff].copy()
    assert train["month"].max() < test["month"].min()
    model = new_model()
    model.fit(train[FEATURES], train["demand"])
    predictions = test[["sku", "month", "demand"]].copy()
    predictions = predictions.rename(columns={"demand": "actual"})
    predictions["seasonal_naive"] = test["lag_12"].round().astype(int)
    predictions["moving_average_3"] = test["mean_3"].round().astype(int)
    predictions["random_forest"] = np.maximum(0, model.predict(test[FEATURES])).round().astype(int)
    scores = {name: metrics(predictions["actual"], predictions[name])
              for name in ("seasonal_naive","moving_average_3","random_forest")}
    return predictions, scores, pd.Timestamp(cutoff)

def new_model():
    return RandomForestRegressor(n_estimators=250, min_samples_leaf=3,
                                 random_state=SEED, n_jobs=1)

def forecast_future(data, horizon=3):
    """Refit on full history and recursively produce 3 future monthly forecasts."""
    features = make_features(data)
    model = new_model().fit(features[FEATURES], features["demand"])
    historical = data.copy()
    results = []
    last_month = historical["month"].max()
    sku_map = data[["sku", "sku_number"]].drop_duplicates()
    for step in range(1, horizon+1):
        next_month = last_month + pd.DateOffset(months=step)
        pending = sku_map.assign(month=next_month, demand=np.nan)
        candidate = pd.concat([historical, pending], ignore_index=True)
        future_features = make_features(candidate)
        current = future_features[future_features["month"] == next_month].copy()
        predicted = np.maximum(0, model.predict(current[FEATURES])).round().astype(int)
        current["forecast_units"] = predicted
        results.append(current[["sku","month","forecast_units"]])
        history_row = current[["sku","sku_number","month","forecast_units"]].rename(
            columns={"forecast_units":"demand"})
        historical = pd.concat([historical, history_row], ignore_index=True)
    return pd.concat(results, ignore_index=True)

def create_chart(predictions, scores, path):
    """Compare forecasting methods on the held-out period."""
    labels = {"seasonal_naive":"Seasonal naive", "moving_average_3":"Moving average (3m)",
              "random_forest":"Random forest"}
    colors = {"seasonal_naive":"#718096","moving_average_3":"#d69e2e","random_forest":"#167b83"}
    agg = predictions.groupby("month")[["actual",*labels]].sum()
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.7,1]})
    axes[0].plot(agg.index,agg["actual"],color="#152e49",linewidth=2.6,marker="o",label="Actual")
    for name,label in labels.items():
        axes[0].plot(agg.index, agg[name],color=colors[name],label=label,marker="o",linewidth=1.7)
    axes[0].set_title("Total demand across 12 synthetic SKUs",loc="left",fontweight="bold",fontsize=12)
    axes[0].set_ylabel("Units")
    axes[0].legend(frameon=False,fontsize=8,loc="best")
    axes[0].tick_params(axis="x",labelrotation=25)
    vals = [scores[k]["WAPE_percent"] for k in labels]
    bars=axes[1].barh(list(labels.values()),vals,color=[colors[k] for k in labels],height=.48)
    axes[1].set_xlabel("WAPE (%) — lower is better")
    axes[1].set_title("SKU-level forecast error",loc="left",fontweight="bold",fontsize=12)
    axes[1].set_xlim(0,max(vals)*1.25)
    for bar,v in zip(bars,vals):
        axes[1].text(v+.25,bar.get_y()+bar.get_height()/2,f"{v:.1f}%",va="center",fontsize=10)
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y" if ax==axes[0] else "x",alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Demand forecasting prototype | six-month holdout",x=.06,ha="left",
                 fontsize=15,fontweight="bold",color="#152e49")
    fig.text(.06,.015,"Synthetic data only. One-step-ahead holdout forecasts; not business performance.",fontsize=9,color="#516170")
    fig.tight_layout(rect=(0,.055,1,.91))
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def run(outdir=ROOT/"outputs", datadir=ROOT/"data"):
    outdir.mkdir(parents=True,exist_ok=True)
    datadir.mkdir(parents=True,exist_ok=True)
    data=generate_data()
    predictions,scores,cutoff=evaluate(data)
    future=forecast_future(data)
    data.to_csv(datadir/"synthetic_monthly_demand.csv",index=False)
    predictions.to_csv(outdir/"holdout_predictions.csv",index=False)
    future.to_csv(outdir/"future_forecasts.csv",index=False)
    best=min(scores,key=lambda method:scores[method]["WAPE_percent"])
    report={"data":"synthetic","n_skus":12,"observations":len(data),"holdout_start":str(cutoff.date()),
            "holdout_end":str(predictions.month.max().date()),"holdout_rows":len(predictions),
            "evaluation":"one-step-ahead with observed history; model fixed before holdout",
            "best_by_WAPE":best,"metrics":scores,
            "note":"Experimental results on simulated data, not evidence of production performance."}
    (outdir/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    create_chart(predictions,scores,outdir/"forecast_comparison.png")
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    args=parser.parse_args()
    print(json.dumps(run(args.output_dir,args.data_dir),indent=2))
