import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')


class SentimentAnalyzer:
    """Упрощённый анализатор тональности (БЕЗ SentenceTransformer)"""

    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.results = {}

    def prepare_data(self, texts, labels):
        """Подготовка данных - только TF-IDF (быстро)"""
        self.vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
        X = self.vectorizer.fit_transform(texts)

        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )

        return X_train, X_test, y_train, y_test

    def train_models(self, X_train, y_train, X_test, y_test):
        """Обучение моделей БЕЗ GridSearch (быстро)"""

        models_config = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'MLPClassifier': MLPClassifier(random_state=42, max_iter=300, hidden_layer_sizes=(50,))
        }

        results = {}

        for name, model in models_config.items():
            print(f"Обучение {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1': f1_score(y_test, y_pred, average='weighted')
            }
            self.models[name] = model

        self.results = results
        return results, self.models

    def predict_sentiment(self, text, model_name='LogisticRegression'):
        """Предсказание тональности"""
        if model_name not in self.models:
            model_name = list(self.models.keys())[0]

        model = self.models[model_name]
        X = self.vectorizer.transform([text])

        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        confidence = max(proba)

        sentiment = "Позитивный" if pred == 1 else "Негативный"
        return sentiment, confidence, proba

    def compare_models_table(self):
        df_results = pd.DataFrame(self.results).T
        return df_results


class RecommendationSystem:
    """Рекомендательная система"""

    def __init__(self):
        self.product_vectors = None
        self.product_names = None
        self.vectorizer = None

    def build_content_based(self, df):
        """Построение рекомендательной системы"""
        product_texts = df.groupby('product').agg({
            'text': lambda x: ' '.join(x),
            'rating': 'mean'
        }).reset_index()

        self.product_names = product_texts['product'].tolist()
        self.vectorizer = TfidfVectorizer(max_features=100)
        self.product_vectors = self.vectorizer.fit_transform(product_texts['text'])
        self.similarity = cosine_similarity(self.product_vectors)

        return self.similarity

    def recommend_by_product(self, product_name, top_n=3):
        """Рекомендации по товару"""
        if product_name not in self.product_names:
            return []

        idx = self.product_names.index(product_name)
        scores = list(enumerate(self.similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        return [(self.product_names[i], score) for i, score in scores]

    def build_user_based_cf(self, df):
        """Упрощённый collaborative filtering"""
        user_item_matrix = df.pivot_table(
            index='user_id',
            columns='product',
            values='rating',
            aggfunc='mean'
        ).fillna(0)

        self.user_item_matrix = user_item_matrix
        self.user_similarity = cosine_similarity(user_item_matrix)
        self.user_ids = user_item_matrix.index.tolist()

        return self.user_similarity

    def recommend_for_user(self, user_id, top_n=3):
        """Персонализированные рекомендации"""
        if user_id not in self.user_ids:
            return []

        user_idx = self.user_ids.index(user_id)
        similar_users = self.user_similarity[user_idx]

        user_ratings = self.user_item_matrix.iloc[user_idx].values
        similar_users_ratings = self.user_item_matrix.values

        predictions = np.zeros(len(self.user_item_matrix.columns))
        for i, sim in enumerate(similar_users):
            if i != user_idx:
                predictions += sim * similar_users_ratings[i]

        if np.sum(similar_users) > 0:
            predictions = predictions / np.sum(similar_users)

        predictions[user_ratings > 0] = -1

        top_indices = np.argsort(predictions)[::-1][:top_n]
        products = self.user_item_matrix.columns.tolist()

        return [(products[i], predictions[i]) for i in top_indices if predictions[i] > 0]


class ReviewClustering:
    """Кластеризация отзывов (упрощённая)"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100)

    def cluster_reviews(self, texts, n_clusters=5):
        """Кластеризация с TF-IDF"""
        vectors = self.vectorizer.fit_transform(texts)
        self.vectors = vectors.toarray()

        # KMeans
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans_labels = self.kmeans.fit_predict(self.vectors)

        # DBSCAN
        self.dbscan = DBSCAN(eps=0.5, min_samples=3, metric='cosine')
        dbscan_labels = self.dbscan.fit_predict(self.vectors)

        return kmeans_labels, dbscan_labels, self.vectors

    def get_cluster_info(self, texts, labels, sentiments):
        """Информация о кластерах"""
        from collections import Counter

        unique_labels = set(labels)
        cluster_info = {}

        for label in unique_labels:
            if label == -1:
                continue
            cluster_texts = [texts[i] for i in range(len(texts)) if labels[i] == label]
            cluster_sentiments = [sentiments[i] for i in range(len(texts)) if labels[i] == label]

            all_words = []
            for text in cluster_texts:
                words = str(text).lower().split()
                all_words.extend([w for w in words if len(w) > 3])

            top_words = Counter(all_words).most_common(10)
            sentiment_ratio = sum(cluster_sentiments) / len(cluster_sentiments) if cluster_sentiments else 0

            cluster_info[label] = {
                'size': len(cluster_texts),
                'top_words': top_words,
                'positive_ratio': sentiment_ratio,
                'example_reviews': cluster_texts[:5]
            }

        return cluster_info

    def reduce_dimensions(self, vectors, method='pca'):
        """Уменьшение размерности"""
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform(vectors)