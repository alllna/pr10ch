import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import pandas as pd
import numpy as np


def create_sentiment_wordcloud(texts, sentiment_type='positive'):
    """Создание облака слов для позитивных/негативных отзывов"""
    filtered_texts = [t for t in texts if isinstance(t, str)]
    if not filtered_texts:
        return None

    text = ' '.join(filtered_texts)

    color_map = 'Greens' if sentiment_type == 'positive' else 'Reds'
    wordcloud = WordCloud(width=800, height=400,
                          background_color='white',
                          colormap=color_map,
                          max_words=100).generate(text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Облако слов: {sentiment_type.capitalize()} отзывы')
    return fig


def plot_rating_distribution(df):
    """График распределения оценок"""
    fig, ax = plt.subplots(figsize=(10, 6))
    rating_counts = df['rating'].value_counts().sort_index()
    bars = ax.bar(rating_counts.index, rating_counts.values,
                  color=['#ff6b6b', '#ffa502', '#ffd32a', '#7bed9f', '#2ed573'])
    ax.set_xlabel('Оценка')
    ax.set_ylabel('Количество отзывов')
    ax.set_title('Распределение оценок')

    for bar, count in zip(bars, rating_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(count), ha='center', va='bottom')

    return fig


def plot_daily_trends(df):
    """Динамика отзывов по дням"""
    daily = df.groupby(df['date'].dt.date).size().reset_index(name='count')
    daily.columns = ['date', 'count']

    fig = px.line(daily, x='date', y='count',
                  title='Динамика отзывов по дням',
                  labels={'date': 'Дата', 'count': 'Количество отзывов'})
    fig.update_traces(line=dict(color='#1e90ff', width=2))
    return fig


def plot_product_stats(df):
    """Статистика по товарам"""
    product_stats = df.groupby('product').agg({
        'rating': 'mean',
        'id': 'count'
    }).reset_index()
    product_stats.columns = ['product', 'avg_rating', 'review_count']
    product_stats = product_stats.sort_values('review_count', ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Количество отзывов
    axes[0].barh(product_stats['product'], product_stats['review_count'], color='#3498db')
    axes[0].set_xlabel('Количество отзывов')
    axes[0].set_title('Популярность товаров')

    # Средний рейтинг
    axes[1].barh(product_stats['product'], product_stats['avg_rating'],
                 color=['#2ecc71' if x >= 4 else '#f39c12' if x >= 3 else '#e74c3c'
                        for x in product_stats['avg_rating']])
    axes[1].set_xlabel('Средний рейтинг')
    axes[1].set_title('Средняя оценка товаров')

    plt.tight_layout()
    return fig


def plot_model_comparison(results_df):
    """Сравнение моделей"""
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(results_df.index))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = results_df[metric].values
        ax.bar(x + i * width, values, width, label=metric.capitalize())

    ax.set_xlabel('Модели')
    ax.set_ylabel('Значение метрики')
    ax.set_title('Сравнение метрик моделей классификации')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df.index, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)

    plt.tight_layout()
    return fig


def plot_cluster_visualization(vectors_2d, labels, title='Визуализация кластеров'):
    """Интерактивная визуализация кластеров"""
    df_plot = pd.DataFrame({
        'x': vectors_2d[:, 0],
        'y': vectors_2d[:, 1],
        'cluster': [str(l) for l in labels]
    })

    fig = px.scatter(df_plot, x='x', y='y', color='cluster',
                     title=title,
                     labels={'x': 'Компонента 1', 'y': 'Компонента 2'},
                     hover_data={'cluster': True})

    fig.update_traces(marker=dict(size=8, opacity=0.7))
    return fig


def plot_roc_curves(models, X_test, y_test):
    """ROC-кривые для всех моделей"""
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for (name, model), color in zip(models.items(), colors):
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'{name} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Случайный классификатор')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC-кривые моделей классификации')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    return fig


def create_comprehensive_report(df, model_results, fig, save_path='student_report.png'):
    """Создание полного отчёта с графиками"""
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    # Распределение оценок
    ax1 = fig.add_subplot(gs[0, 0])
    rating_counts = df['rating'].value_counts().sort_index()
    ax1.bar(rating_counts.index, rating_counts.values, color='#3498db')
    ax1.set_title('Распределение оценок')
    ax1.set_xlabel('Оценка')
    ax1.set_ylabel('Количество')

    # Динамика отзывов
    ax2 = fig.add_subplot(gs[0, 1])
    daily = df.groupby(df['date'].dt.date).size()
    if len(daily) > 0:
        ax2.plot(daily.index[:30], daily.values[:30], 'b-o', markersize=4)
        ax2.set_title('Динамика отзывов (последние 30 дней)')
        ax2.tick_params(axis='x', rotation=45)

    # Соотношение тональностей
    ax3 = fig.add_subplot(gs[0, 2])
    if 'sentiment' in df.columns:
        sentiment_counts = df['sentiment'].value_counts()
        ax3.pie(sentiment_counts.values, labels=['Негатив', 'Позитив'],
                colors=['#e74c3c', '#2ecc71'], autopct='%1.1f%%')
        ax3.set_title('Соотношение тональностей')

    # Топ товаров по доле позитива
    ax4 = fig.add_subplot(gs[1, 0])
    if 'sentiment' in df.columns:
        product_positivity = df.groupby('product').agg({
            'sentiment': lambda x: (sum(x) / len(x)) if len(x) > 0 else 0
        }).sort_values('sentiment', ascending=True)
        top_products = product_positivity.tail(5)
        ax4.barh(top_products.index, top_products['sentiment'], color='#27ae60')
        ax4.set_title('Топ-5 товаров по доле позитива')
        ax4.set_xlabel('Доля позитивных отзывов')

    # Топ негативных слов
    ax5 = fig.add_subplot(gs[1, 1])
    negative_texts = df[df['sentiment'] == 0]['text'].tolist() if 'sentiment' in df.columns else []
    if negative_texts:
        from collections import Counter
        all_words = []
        for text in negative_texts:
            words = str(text).lower().split()
            all_words.extend([w for w in words if len(w) > 3])
        top_words = Counter(all_words).most_common(5)
        words, counts = zip(*top_words) if top_words else ([], [])
        ax5.bar(words, counts, color='#e74c3c')
        ax5.set_title('Топ-5 слов в негативных отзывах')
        ax5.tick_params(axis='x', rotation=45)

    # Метрики модели
    ax6 = fig.add_subplot(gs[1, 2])
    if model_results:
        models = list(model_results.keys())
        f1_scores = [model_results[m]['f1'] for m in models]
        ax6.bar(models, f1_scores, color='#9b59b6')
        ax6.set_title('F1-score моделей')
        ax6.set_ylim(0, 1)
        ax6.tick_params(axis='x', rotation=45)

    # Популярность товаров
    ax7 = fig.add_subplot(gs[2, 0])
    product_counts = df['product'].value_counts().head(5)
    ax7.bar(product_counts.index, product_counts.values, color='#f39c12')
    ax7.set_title('Топ-5 популярных товаров')
    ax7.tick_params(axis='x', rotation=45)

    # Средний рейтинг по товарам
    ax8 = fig.add_subplot(gs[2, 1])
    avg_rating = df.groupby('product')['rating'].mean().sort_values(ascending=False).head(5)
    ax8.bar(avg_rating.index, avg_rating.values, color='#1abc9c')
    ax8.set_title('Топ-5 товаров по рейтингу')
    ax8.tick_params(axis='x', rotation=45)
    ax8.set_ylim(0, 5)

    # Заглушка для пустого места
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.text(0.5, 0.5, 'ML Анализ Отзывов\nФинальный проект\nОценка 5',
             ha='center', va='center', fontsize=14, transform=ax9.transAxes)
    ax9.axis('off')

    plt.suptitle('Отчёт по анализу отзывов', fontsize=18, fontweight='bold')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig