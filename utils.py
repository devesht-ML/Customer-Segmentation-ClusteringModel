import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

def predict_customer_segment(recency, frequency, monetary,
                             scaler, pca, kmeans, cluster_info):

    X = np.array([[recency, frequency, monetary]])

    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    cluster = kmeans.predict(X_pca)[0]

    center = kmeans.cluster_centers_[cluster].reshape(1, -1)
    distance = euclidean_distances(X_pca, center)[0][0]

    similarity = round((1 / (1 + distance)) * 100, 2)

    return {
        "cluster": int(cluster),
        "similarity_score": similarity,
        "customer_type": cluster_info[cluster]["label"],
        "reason": cluster_info[cluster]["reason"]
    }
