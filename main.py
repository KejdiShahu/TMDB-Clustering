import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

RESULT_FOLDER = "results"


def load_data(
    movies_path="datasets/tmdb_5000_movies.csv",
    credits_path="datasets/tmdb_5000_credits.csv",
):
    try:
        movies = pd.read_csv(movies_path)
        credits = pd.read_csv(credits_path)
    except FileNotFoundError:
        raise FileNotFoundError("Something went wrong!")

    credits = credits.rename(columns={"movie_id": "id"})
    df = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")
    print(f"Loaded {len(df):,} movies with {df.shape[1]} columns.")
    return df


def build_features(df):
    df = df.copy()

    feature_cols = [
        "budget",
        "revenue",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity",
    ]

    X = df[feature_cols].copy()
    X = X.replace(0, np.nan)
    X = X.fillna(X.median(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Feature matrix shape: {X_scaled.shape}")
    return X_scaled, df, feature_cols


def run_kmeans(X_scaled, k_range=range(2, 11)):
    inertias = []
    silhouette_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels, sample_size=2000, random_state=42)
        silhouette_scores.append(sil)
        print(f"  K={k:2d}  Inertia={km.inertia_:,.0f}  Silhouette={sil:.4f}")

    best_k = list(k_range)[np.argmax(silhouette_scores)]
    print(f"\nBest K (highest silhouette): {best_k}")

    best_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    best_labels = best_km.fit_predict(X_scaled)

    return best_km, best_labels, best_k, inertias, silhouette_scores, k_range


def run_dbscan(X_scaled, eps=1.5, min_samples=10):
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X_scaled)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"\nDBSCAN  eps={eps}  min_samples={min_samples}")
    print(f"  Clusters found : {n_clusters}")
    print(f"  Noise points   : {n_noise} ({100 * n_noise / len(labels):.1f}%)")

    if n_clusters >= 2:
        mask = labels != -1
        sil = silhouette_score(
            X_scaled[mask],
            labels[mask],
            sample_size=min(2000, mask.sum()),
            random_state=42,
        )
        print(f"  Silhouette (non-noise): {sil:.4f}")
    else:
        sil = None
        print("  Silhouette: N/A (fewer than 2 clusters)")

    return labels, n_clusters, sil


def plot_silhouette(X_scaled, labels, title="Silhouette Plot"):
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)

    if len(unique_labels) < 2:
        print("Silhouette plot skipped: fewer than 2 clusters.")
        return None

    n_clusters = len(unique_labels)
    sample_mask = labels != -1
    X_plot = X_scaled[sample_mask]
    y_plot = labels[sample_mask]

    sil_vals = silhouette_samples(X_plot, y_plot)
    avg_sil = sil_vals.mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    y_lower = 10
    colors = cm.nipy_spectral(np.linspace(0.1, 0.9, n_clusters))

    for i, (cluster_id, color) in enumerate(zip(unique_labels, colors)):
        vals = np.sort(sil_vals[y_plot == cluster_id])
        size = vals.shape[0]
        y_upper = y_lower + size
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            vals,
            facecolor=color,
            edgecolor=color,
            alpha=0.7,
            label=f"Cluster {cluster_id} (n={size})",
        )
        y_lower = y_upper + 10

    ax.axvline(
        x=avg_sil, color="red", linestyle="--", label=f"Avg silhouette = {avg_sil:.3f}"
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Cluster")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig


def plot_elbow(k_range, inertias, silhouette_scores):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(list(k_range), inertias, "bo-")
    ax1.set_title("Elbow Method – Inertia vs K")
    ax1.set_xlabel("Number of clusters (K)")
    ax1.set_ylabel("Inertia")
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), silhouette_scores, "go-")
    ax2.set_title("Silhouette Score vs K")
    ax2.set_xlabel("Number of clusters (K)")
    ax2.set_ylabel("Silhouette score")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_pca_clusters(X_scaled, labels_km, labels_db):
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    var_ex = pca.explained_variance_ratio_

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    sc1 = ax1.scatter(X_2d[:, 0], X_2d[:, 1], c=labels_km, cmap="tab10", s=5, alpha=0.5)
    ax1.set_title("K-Means clusters (PCA 2D)")
    ax1.set_xlabel(f"PC1 ({var_ex[0] * 100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({var_ex[1] * 100:.1f}% var)")
    plt.colorbar(sc1, ax=ax1)

    sc2 = ax2.scatter(X_2d[:, 0], X_2d[:, 1], c=labels_db, cmap="tab10", s=5, alpha=0.5)
    ax2.set_title("DBSCAN clusters (PCA 2D)  —  grey = noise")
    ax2.set_xlabel(f"PC1 ({var_ex[0] * 100:.1f}% var)")
    ax2.set_ylabel(f"PC2 ({var_ex[1] * 100:.1f}% var)")
    plt.colorbar(sc2, ax=ax2)

    plt.tight_layout()
    return fig


def evaluate_clusters(df, labels_km, labels_db, best_k):
    df = df.copy()
    df["km_cluster"] = labels_km
    df["db_cluster"] = labels_db

    print("\n" + "=" * 60)
    print(f"K-MEANS  ({best_k} clusters) – Cluster Profiles")
    print("=" * 60)

    numeric_cols = [
        "budget",
        "revenue",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    existing = [c for c in numeric_cols if c in df.columns]

    summary = df.groupby("km_cluster")[existing].median()
    print(summary.to_string())

    print("\n" + "=" * 60)
    print("DBSCAN – Cluster Size Distribution")
    print("=" * 60)
    counts = df["db_cluster"].value_counts().sort_index()
    print(counts.to_string())


def compare_algorithms(best_k, km_sil, db_n_clusters, db_sil):
    print("\n" + "=" * 60)
    print("ALGORITHM COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<35} {'K-Means':>10} {'DBSCAN':>10}")
    print("-" * 60)
    print(f"{'Number of clusters':<35} {best_k:>10} {db_n_clusters:>10}")
    km_s = f"{km_sil:.4f}" if km_sil else "N/A"
    db_s = f"{db_sil:.4f}" if db_sil else "N/A"
    print(f"{'Silhouette score':<35} {km_s:>10} {db_s:>10}")
    print(f"{'Handles noise points?':<35} {'No':>10} {'Yes':>10}")
    print(f"{'Requires k upfront?':<35} {'Yes':>10} {'No':>10}")
    print(f"{'Cluster shape':<35} {'convex':>10} {'arbitrary':>10}")
    print("=" * 60)


def main():
    print("=" * 60)
    print("  TMDB MOVIE CLUSTERING ANALYSIS")
    print("=" * 60)

    print("\n[1] Loading data…")
    df = load_data()

    print("\n[2] Engineering features…")
    X_scaled, df_feat, feature_cols = build_features(df)

    print("\n[3] Running K-Means (k = 2–10)…")
    best_km, labels_km, best_k, inertias, sil_scores, k_range = run_kmeans(X_scaled)

    km_sil = silhouette_score(X_scaled, labels_km, sample_size=2000, random_state=42)
    print(f"Final K-Means silhouette: {km_sil:.4f}")

    print("\n[4] Running DBSCAN…")
    labels_db, db_n_clusters, db_sil = run_dbscan(X_scaled, eps=1.5, min_samples=10)

    print("\n[5] Generating plots…")

    fig_elbow = plot_elbow(k_range, inertias, sil_scores)
    fig_elbow.savefig(f"{RESULT_FOLDER}/plot_elbow_silhouette.png", dpi=150)
    print("  Saved: plot_elbow_silhouette.png")

    fig_sil_km = plot_silhouette(
        X_scaled, labels_km, title=f"K-Means Silhouette (K={best_k})"
    )
    if fig_sil_km:
        fig_sil_km.savefig(f"{RESULT_FOLDER}/plot_silhouette_kmeans.png", dpi=150)
        print("  Saved: plot_silhouette_kmeans.png")

    fig_sil_db = plot_silhouette(
        X_scaled, labels_db, title="DBSCAN Silhouette (non-noise points)"
    )
    if fig_sil_db:
        fig_sil_db.savefig("plot_silhouette_dbscan.png", dpi=150)
        print("  Saved: plot_silhouette_dbscan.png")

    fig_pca = plot_pca_clusters(X_scaled, labels_km, labels_db)
    fig_pca.savefig(f"{RESULT_FOLDER}/plot_pca_clusters.png", dpi=150)
    print("  Saved: plot_pca_clusters.png")

    print("\n[6] Evaluating clusters…")
    evaluate_clusters(df_feat, labels_km, labels_db, best_k)
    compare_algorithms(best_k, km_sil, db_n_clusters, db_sil)

    plt.show()
    print("\nDone ✓")


if __name__ == "__main__":
    main()
