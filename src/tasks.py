import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_style('whitegrid')


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and merging red and white wine datasets.

    Note: Don't forget to add the 'type' attribute.
    """
    red = pd.read_csv(red_path, sep=';')
    white = pd.read_csv(white_path, sep=';')

    red['type'] = 'red'
    white['type'] = 'white'

    data = pd.concat([red, white], ignore_index=True)
    data.columns = data.columns.str.strip()
    data = data.dropna().drop_duplicates().reset_index(drop=True)

    return data


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Removing outliers from a dataset using the IQR method."""
    df_clean = df.copy()

    columns = features.columns if isinstance(features, pd.DataFrame) else features
    mask = pd.Series(True, index=df_clean.index)
    for col in columns:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask &= df_clean[col].between(lower, upper)

    return df_clean[mask].reset_index(drop=True)


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Encoding of categorical variables."""
    data_encoded = data.copy()

    if 'type' in data_encoded.columns:
        data_encoded = pd.get_dummies(data_encoded,
                                      columns=['type'],
                                      prefix='type',
                                      dtype=int)

    return data_encoded


def scale_features(
    X_train: pd.DataFrame
) -> np.ndarray:
    """Standartization (scaling) of features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    return X_train_scaled


def apply_pca(X: pd.DataFrame) -> np.ndarray:
    """
    Application of the principal component analysis (PCA) method.
    """
    X_scaled = scale_features(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    return X_pca


def find_optimal_clusters(X_pca: np.ndarray,
                          k_range: range = range(2, 11)) -> int:
    """Grid search over the number of clusters using the silhouette score."""
    best_k, best_score = k_range[0], -1.0
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10,
                        random_state=42).fit_predict(X_pca)
        score = silhouette_score(X_pca, labels)
        if score > best_score:
            best_k, best_score = k, score

    return best_k


def perform_clustering(X_pca: np.ndarray) -> dict[str, float | np.ndarray]:
    """Performing clustering based on PCA results."""
    # K-means
    best_k = find_optimal_clusters(X_pca)
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_pca)

    # Model evaluation
    score = silhouette_score(X_pca, labels)
    results = {'labels': labels, 'silhouette_score': float(score)}

    return results


def main():
    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Unsupervised learning task
    X_features = data.drop(['quality'], axis=1)
    X_pca = apply_pca(X_features)
    clustering_results = perform_clustering(X_pca)
    print("\nClustering Results:")
    print(f"Silhouette coefficient: {clustering_results['silhouette_score']:.4f}")

    # Visualization of clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0],
                    y=X_pca[:, 1],
                    hue=clustering_results['labels'],
                    palette='viridis')
    plt.title('K-means Clustering')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()


if __name__ == "__main__":
    main()
