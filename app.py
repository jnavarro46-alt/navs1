# Streamlit dashboard: Public Restroom Usage Pattern Analysis (K-Means) - Bunawan
# NOTE: Default data is SYNTHETIC placeholder data. NOT real findings.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

RS = 42
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BASE_FEATURES = ["visitor_count", "water_consumption", "supply_usage", "cleaning_frequency",
                 "complaint_count", "downtime_hours", "complaints_per_100_visitors",
                 "special_event_flag"]
REQUIRED = ["facility_id", "facility_type", "date", "day_of_week", "time_slot", "visitor_count",
            "water_consumption", "supply_usage", "cleaning_frequency", "complaint_count",
            "downtime_hours", "special_event_flag"]

st.set_page_config(page_title="Restroom Usage Analysis - Bunawan", layout="wide")


@st.cache_data
def make_synthetic_data(n_days=60, seed=RS):
    rng = np.random.default_rng(seed)
    facilities = {"F1 Public Market": ("Market", 120), "F2 Municipal Hall": ("Hall", 45),
                  "F3 Bus Terminal": ("Terminal", 90), "F4 Public Plaza": ("Plaza", 30),
                  "F5 Public School": ("School", 70)}
    slots = ["06-09", "09-12", "12-15", "15-18", "18-21"]
    slot_w = {"06-09": 1.2, "09-12": 1.0, "12-15": 0.9, "15-18": 0.8, "18-21": 0.5}
    rows = []
    for d in pd.date_range("2026-01-05", periods=n_days):
        dow = d.day_name()
        weekend = dow in ("Saturday", "Sunday")
        event = int(rng.random() < 0.08)
        for fid, (ftype, base) in facilities.items():
            for s in slots:
                w = slot_w[s]
                if ftype in ("School", "Hall") and weekend: w *= 0.2
                if ftype in ("Market", "Plaza") and weekend: w *= 1.4
                if event: w *= 1.8
                v = max(0, int(rng.normal(base * w, base * w * 0.2)))
                rows.append([fid, ftype, d, dow, s, v,
                             max(v * rng.uniform(4, 8) + rng.normal(0, 10), 0),
                             v * rng.uniform(0.03, 0.06),
                             max(1, int(round(v / 40 + rng.normal(0, 0.4)))),
                             int(rng.poisson(max(0.05, v / 60))),
                             float(rng.exponential(0.3)) if rng.random() < 0.06 else 0.0,
                             event])
    return pd.DataFrame(rows, columns=REQUIRED)


@st.cache_data
def prepare(df):
    d = df.copy()
    for c in ["visitor_count", "water_consumption", "supply_usage", "cleaning_frequency",
              "complaint_count", "downtime_hours"]:
        d[c] = d[c].fillna(d[c].median())
    d["complaints_per_100_visitors"] = d["complaint_count"] / (d["visitor_count"].clip(lower=1) / 100)
    return d


def recommend(v, comp, v_hi, v_lo, c_hi):
    if v >= v_hi and comp >= c_hi:
        return "HIGH", "Increase cleaning frequency; extra staff at peak slots; extra supplies; inspect for repairs."
    if v >= v_hi:
        return "HIGH", "Increase cleaning frequency at peak slots; keep supplies well stocked."
    if comp >= c_hi:
        return "MEDIUM", "Investigate complaints (cleanliness, repairs); do spot checks."
    if v <= v_lo:
        return "LOW", "Maintain minimum schedule; reduce refill frequency to save resources."
    return "MEDIUM", "Keep regular schedule; monitor weekly."


# ------------------------------------------------------------------ sidebar
st.title("Public Restroom Usage Pattern Analysis (K-Means)")
st.caption("Selected Public Facilities of Bunawan, Agusan del Sur · BSIS Capstone 1 prototype")

st.sidebar.header("Data")
source = st.sidebar.radio("Data source", ["Synthetic placeholder data", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV file", type=["csv"])
    if up is None:
        st.info("Upload a CSV with columns: " + ", ".join(REQUIRED))
        st.stop()
    raw = pd.read_csv(up, parse_dates=["date"])
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()
else:
    raw = make_synthetic_data()
    st.warning("Showing SYNTHETIC placeholder data. These are not real findings.")

data = prepare(raw)

st.sidebar.header("Filters")
facs = st.sidebar.multiselect("Facility", sorted(data["facility_id"].unique()),
                              default=sorted(data["facility_id"].unique()))
dmin, dmax = data["date"].min().date(), data["date"].max().date()
dr = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(dr, (tuple, list)) and len(dr) == 2:
    d0, d1 = dr
else:
    d0 = d1 = dr[0] if isinstance(dr, (tuple, list)) else dr
data = data[data["facility_id"].isin(facs) & (data["date"].dt.date >= d0) & (data["date"].dt.date <= d1)].copy()

st.sidebar.header("Model settings")
K = st.sidebar.slider("Number of clusters (k)", 2, 8, 3)
feats = st.sidebar.multiselect("Features for clustering", BASE_FEATURES, default=BASE_FEATURES)
contam = st.sidebar.slider("Anomaly share (Isolation Forest)", 0.005, 0.10, 0.02, 0.005)

if len(data) < 50 or len(feats) < 2:
    st.error("Not enough records or features selected. Adjust the filters.")
    st.stop()

# ------------------------------------------------------------------ modeling
X = StandardScaler().fit_transform(data[feats].astype(float))
km = KMeans(n_clusters=K, n_init=10, random_state=RS).fit(X)
data["cluster"] = km.labels_
pcs = PCA(n_components=2, random_state=RS).fit(X)
P = pcs.transform(X)
data["pc1"], data["pc2"] = P[:, 0], P[:, 1]
data["anomaly"] = IsolationForest(contamination=contam, random_state=RS).fit_predict(X) == -1

prof = data.groupby("cluster")[BASE_FEATURES].mean().round(2)
prof["n_records"] = data["cluster"].value_counts().sort_index()
n = len(prof)
rv = prof["visitor_count"].rank(method="first")
rc = prof["complaints_per_100_visitors"].rank(method="first")
prof["label"] = [
    ("High-usage" if rv[c] > 2 * n / 3 else "Medium-usage" if rv[c] > n / 3 else "Low-usage") + ", " +
    ("high-complaint" if rc[c] > 2 * n / 3 else "moderate-complaint" if rc[c] > n / 3 else "low-complaint")
    for c in prof.index]
v_hi, v_lo = prof["visitor_count"].quantile(0.67), prof["visitor_count"].quantile(0.33)
c_hi = prof["complaints_per_100_visitors"].quantile(0.67)
rec = prof.apply(lambda r: pd.Series(recommend(r["visitor_count"], r["complaints_per_100_visitors"],
                                               v_hi, v_lo, c_hi), index=["priority", "recommendation"]), axis=1)
plan = prof[["label", "n_records", "visitor_count", "complaints_per_100_visitors"]].join(rec)
data["cluster_label"] = data["cluster"].map(prof["label"])
data["priority"] = data["cluster"].map(rec["priority"])

rank = data.groupby("facility_id").agg(
    avg_visitors=("visitor_count", "mean"), total_complaints=("complaint_count", "sum"),
    downtime_hours=("downtime_hours", "sum"), anomalies=("anomaly", "sum"),
    pct_high_priority=("priority", lambda s: (s == "HIGH").mean() * 100)
).round(2).sort_values("pct_high_priority", ascending=False)

# ------------------------------------------------------------------ pages
tabs = st.tabs(["1. Data Exploration", "2. Cluster Analysis", "3. Usage Patterns",
                "4. Insights", "5. Decision Support", "6. Reporting"])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Facilities", data["facility_id"].nunique())
    c3.metric("Missing values (raw)", int(raw.isna().sum().sum()))
    st.subheader("Summary statistics")
    st.dataframe(data[["visitor_count", "water_consumption", "supply_usage", "cleaning_frequency",
                       "complaint_count", "downtime_hours"]].describe().T.round(2))
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    data.groupby("facility_id")["visitor_count"].mean().plot.bar(ax=ax[0], color="steelblue")
    ax[0].set_title("Avg visitors per slot")
    data["visitor_count"].plot.hist(bins=30, ax=ax[1], color="seagreen"); ax[1].set_title("visitor_count distribution")
    data.groupby("date")["visitor_count"].sum().plot(ax=ax[2], color="darkorange"); ax[2].set_title("Daily visitors")
    plt.tight_layout(); st.pyplot(fig)

with tabs[1]:
    ks = list(range(2, 9))
    inert, sils = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(X)
        inert.append(m.inertia_)
        sils.append(silhouette_score(X, m.labels_, sample_size=min(3000, len(X)), random_state=RS))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ks, inert, marker="o"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(ks, sils, marker="o", color="green"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
    plt.tight_layout(); st.pyplot(fig)
    st.caption(f"Highest silhouette at k = {ks[int(np.argmax(sils))]}. Currently using k = {K} (sidebar).")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sc = ax[0].scatter(data["pc1"], data["pc2"], c=data["cluster"], cmap="tab10", s=10, alpha=0.7)
    ax[0].legend(*sc.legend_elements(), title="Cluster"); ax[0].set_title("Clusters (PCA 2D)")
    data["cluster"].value_counts().sort_index().plot.bar(ax=ax[1], color="slategray"); ax[1].set_title("Cluster sizes")
    plt.tight_layout(); st.pyplot(fig)

    sil = silhouette_score(X, data["cluster"], sample_size=min(3000, len(X)), random_state=RS)
    aris = [adjusted_rand_score(data["cluster"], KMeans(n_clusters=K, n_init=10, random_state=s).fit_predict(X))
            for s in range(10)]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette", f"{sil:.3f}")
    m2.metric("Davies-Bouldin", f"{davies_bouldin_score(X, data['cluster']):.3f}")
    m3.metric("Calinski-Harabasz", f"{calinski_harabasz_score(X, data['cluster']):.1f}")
    m4.metric("Stability (mean ARI)", f"{np.mean(aris):.3f}")

with tabs[2]:
    heat = data.pivot_table(index="day_of_week", columns="time_slot", values="visitor_count",
                            aggfunc="mean").reindex([d for d in DAYS if d in data["day_of_week"].unique()])
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(heat, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns)
    ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
    fig.colorbar(im, label="avg visitors"); ax.set_title("Usage heatmap: day vs time slot")
    st.pyplot(fig)
    ft = st.selectbox("Drill down: facility", sorted(data["facility_id"].unique()))
    sub = data[data["facility_id"] == ft]
    st.dataframe(sub.pivot_table(index="time_slot", columns="day_of_week", values="visitor_count",
                                 aggfunc="mean").round(1))

with tabs[3]:
    st.subheader("Cluster profile cards")
    cols = st.columns(min(K, 4))
    for i, c in enumerate(prof.index):
        with cols[i % len(cols)]:
            st.markdown(f"**Cluster {c}**  \n{prof.loc[c, 'label']}")
            st.write(f"Records: {int(prof.loc[c, 'n_records'])}")
            st.write(f"Avg visitors: {prof.loc[c, 'visitor_count']}")
            st.write(f"Complaints/100 visitors: {prof.loc[c, 'complaints_per_100_visitors']}")
    st.dataframe(prof)
    st.subheader("Facility share per cluster")
    st.dataframe(pd.crosstab(data["facility_id"], data["cluster_label"], normalize="index").round(2))
    st.subheader("Anomaly timeline")
    da = data[data["anomaly"]].groupby("date").size()
    fig, ax = plt.subplots(figsize=(10, 3)); ax.bar(da.index, da.values, color="crimson")
    ax.set_title("Records flagged per day"); st.pyplot(fig)
    st.dataframe(data[data["anomaly"]][["facility_id", "date", "time_slot", "visitor_count",
                                         "complaint_count", "downtime_hours"]].head(30))

with tabs[4]:
    st.subheader("Recommendations per cluster")
    st.dataframe(plan)
    st.subheader("Facility maintenance priority ranking")
    st.dataframe(rank)
    st.caption("Rule-based starting points. Validate with caretakers and LGU staff.")

with tabs[5]:
    st.subheader("Download reports")
    st.download_button("Clustered records (CSV)", data.drop(columns=["pc1", "pc2"]).to_csv(index=False),
                       "clustered_records.csv", "text/csv")
    st.download_button("Cluster plan (CSV)", plan.to_csv(), "cluster_plan.csv", "text/csv")
    st.download_button("Facility priority ranking (CSV)", rank.to_csv(), "facility_priority_ranking.csv", "text/csv")
