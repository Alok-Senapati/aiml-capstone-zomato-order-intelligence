"""Measure behavioural clusters, basket anomalies and restaurant recommendations."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import skew, zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.reporting import split, table, write


def clusters():
    """Compare K-means fits and return the segment profiles and PCA report sections."""
    customers = pd.read_csv("data/customers.csv").drop(columns=["customer_id", "city"])
    scaled = StandardScaler().fit_transform(customers)
    distances = pdist(scaled)
    # Match each condensed distance to the same pair of cluster labels.
    upper = np.triu_indices(len(scaled), 1)
    rows, fits = [], {}
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
        labels = model.labels_
        same_cluster = labels[upper[0]] == labels[upper[1]]
        rows.append(
            dict(
                K=k,
                WCSS=model.inertia_,
                Dunn=distances[~same_cluster].min() / distances[same_cluster].max(),
            )
        )
        fits[k] = model
    model = fits[3]
    profiles = customers.groupby(model.labels_).mean()
    profiles["size"] = np.bincount(model.labels_)
    descriptions = {
        profiles["avg_order_value_inr"].idxmin(): (
            "Occasional buyers",
            "Offer a repeat-order reminder.",
        ),
        profiles["promo_share"].idxmax(): ("Deal regulars", "Offer a targeted weekday voucher."),
        profiles["late_night_share"].idxmax(): (
            "Late-night premium buyers",
            "Promote late-night inventory.",
        ),
    }
    profiles[["segment", "action"]] = pd.DataFrame.from_dict(descriptions, orient="index")
    pca = PCA().fit(scaled)
    variance = pca.explained_variance_ratio_
    assert abs(variance.sum() - 1) <= 1e-6
    coords = pd.DataFrame(pca.transform(model.cluster_centers_)[:, :2], columns=["PC1", "PC2"])
    coords.insert(0, "segment", profiles["segment"])
    return (
        table(pd.DataFrame(rows)),
        "Three clusters capture the largest remaining drop after two and have the highest "
        "Dunn index. Dunn depends on the closest pair and the widest cluster, so a single boundary "
        "point can outweigh visible changes in within-cluster dispersion.",
        table(profiles),
        table(pd.DataFrame({"component": range(1, 5), "explained": variance})),
        f"{np.searchsorted(variance.cumsum(), 0.95) + 1} components retain 95% of variance.",
        table(coords),
        "PCA preserves variance through linear combinations of the four inputs. "
        "A two-axis projection can hide differences on the remaining axes.",
    )


def anomalies():
    """Evaluate basket anomaly methods against the known synthetic anomaly IDs."""
    orders = pd.concat(split(), ignore_index=True)
    columns = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    values = orders[columns].fillna(orders[columns].median())
    value = values["order_value_inr"]
    actual = orders["order_id"].isin(pd.read_csv("data/anomaly_truth.csv")["order_id"])
    q1, q3 = value.quantile([0.25, 0.75])
    iqr = q3 - q1

    def evaluate(name, flags):
        """Summarize a boolean prediction mask against the aligned anomaly labels.

        Args:
            name (str): Anomaly method label.
            flags (ArrayLike): Boolean predictions in the same order as the known labels.
        """
        tp = (actual & flags).sum()
        return dict(
            method=name,
            flagged=flags.sum(),
            true_positives=tp,
            precision=tp / max(1, flags.sum()),
            recall=tp / actual.sum(),
            F1=2 * tp / (flags.sum() + actual.sum()),
        )

    sensitivity = [
        evaluate(
            f"Isolation forest {level:g}",
            IsolationForest(contamination=level, random_state=42).fit_predict(values) == -1,
        )
        for level in [0.005, 0.01, 0.02]
    ]
    metrics = [
        evaluate("Absolute z > 3", abs(zscore(value)) > 3),
        evaluate("IQR", (value < q1 - 1.5 * iqr) | (value > q3 + 1.5 * iqr)),
        sensitivity[1],
    ]
    winner = max(metrics, key=lambda row: row["F1"])
    training_skew = skew(split()[0]["order_value_inr"], bias=False)
    return (
        table(pd.DataFrame(metrics)),
        table(pd.DataFrame(sensitivity)),
        f"I would deploy {winner['method']} for these synthetic baskets based on its F1 of "
        f"{winner['F1']:.3f}. The Part A training value skew is {training_skew:.3f}. A long right "
        "tail makes standard deviations hard to interpret. If extremes become common enough, "
        "they raise the mean and spread and can mask anomalies. Here the injected values are "
        "rare and far above ordinary orders, as the z-score recall shows.",
    )


class Recommender:
    """Predict user ratings using positively similar items and centered ratings."""

    def __init__(self, ratings):
        """Fit per-user means and item cosine similarities from observed training ratings.

        Args:
            ratings (pd.DataFrame): Observed user_id, restaurant_id and rating values.
        """
        matrix = ratings.pivot(
            index="user_id", columns="restaurant_id", values="rating"
        ).sort_index(axis=1)
        self.global_mean = ratings.rating.mean()
        self.means = matrix.mean(axis=1)
        self.centred = matrix.sub(self.means, axis=0)
        self.similarity = pd.DataFrame(
            cosine_similarity(self.centred.fillna(0).T),
            index=matrix.columns,
            columns=matrix.columns,
        )

    def predict(self, user, item):
        """Predict a rating using at most ten neighbors and fall back to a known mean.

        Args:
            user (int): User ID from the ratings panel.
            item (int): Restaurant ID to score.
        """
        if user not in self.means:
            return self.global_mean
        ratings = self.centred.loc[user].dropna()
        if item not in self.similarity:
            return self.means[user]
        similarity = self.similarity.loc[ratings.index, item]
        similarity = similarity[(similarity > 0) & (similarity.index != item)]
        neighbours = similarity.nlargest(10, keep="first")
        if neighbours.empty:
            return self.means[user]
        return (
            self.means[user]
            + neighbours.dot(ratings.loc[neighbours.index]) / neighbours.abs().sum()
        )


def recommend():
    """Evaluate recommendation error and produce top-five lists from a full-data refit."""
    ratings = pd.read_csv("data/interactions.csv")
    fit, test = train_test_split(ratings, test_size=0.2, random_state=42)
    model = Recommender(fit)
    predictions = [model.predict(row.user_id, row.restaurant_id) for row in test.itertuples()]
    global_rmse = root_mean_squared_error(test.rating, np.full(len(test), model.global_mean))
    cf_rmse = root_mean_squared_error(test.rating, predictions)
    full = Recommender(ratings)
    recommendations = []
    for user in [1, 2, 3]:
        known = ratings.loc[ratings.user_id == user, "restaurant_id"]
        unseen = full.similarity.index.difference(known)
        ranked = sorted(
            ((item, round(full.predict(user, item), 6)) for item in unseen),
            key=lambda pair: (-pair[1], pair[0]),
        )
        recommendations.extend(
            dict(user=user, restaurant=item, rating=rating) for item, rating in ranked[:5]
        )
    sparsity = 1 - len(ratings) / (ratings.user_id.nunique() * ratings.restaurant_id.nunique())
    return (
        f"Sparsity is {sparsity:.2%}. The global mean has RMSE {global_rmse:.4f} and "
        f"item-based filtering has RMSE {cf_rmse:.4f}. Even in this sparse panel, some "
        "restaurants have enough shared raters to capture taste preferences.",
        "The estimator uses up to ten positively similar rated neighbours. Similarity ties "
        "use smaller restaurant IDs. Without neighbours it uses the user's mean, or the "
        "training global mean for an unseen user. The lists use a full refit and exclude all known ratings.",
        table(pd.DataFrame(recommendations)),
    )


def main():
    """Run the three batch analyses and write the customer-intelligence report."""
    with threadpool_limits(limits=2):
        write(
            "reports/partC_customer_intelligence.md",
            "# Customer intelligence",
            "## Segmentation",
            *clusters(),
            "## Anomaly detection",
            *anomalies(),
            "## Recommendations",
            *recommend(),
        )
    print(
        "Customer intelligence: six clustering fits, three anomaly methods and three recommendation lists"
    )


if __name__ == "__main__":
    main()
