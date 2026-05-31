import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
import uuid

# Импорт модулей
from data_generator import generate_extended_dataset
from models import SentimentAnalyzer, RecommendationSystem, ReviewClustering
from db_manager import DatabaseManager
from visualization import *
from utils import log_action, mask_phone, mask_name, get_top_words

# Настройка страницы
st.set_page_config(
    page_title="Анализ отзывов | ML Продукт",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Инициализация сессии
if 'user_id' not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())[:8]
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = None
if 'rec_system' not in st.session_state:
    st.session_state.rec_system = None
if 'df' not in st.session_state:
    st.session_state.df = None

# Инициализация БД
db = DatabaseManager()
db.update_session(st.session_state.user_id)

# Заголовок
st.title("ML-продукт для анализа отзывов интернет-магазина")
st.markdown("---")

# Боковая панель
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/review.png", width=80)
    st.markdown(f"**Ваш ID:** `{st.session_state.user_id}`")

    st.markdown("---")
    st.subheader("Загрузка данных")

    data_option = st.radio(
        "Выберите источник данных:",
        ["Генерация нового датасета", "Загрузка CSV файла"]
    )

    if data_option == "Генерация нового датасета":
        n_samples = st.slider("Количество записей:", 500, 5000, 2000)
        if st.button("Сгенерировать датасет"):
            with st.spinner("Генерация данных..."):
                st.session_state.df = generate_extended_dataset(n_samples)
                st.success(f"Сгенерировано {len(st.session_state.df)} записей!")
                log_action(st.session_state.user_id, "generate_dataset", f"n={n_samples}")
    else:
        uploaded_file = st.file_uploader("Выберите CSV файл", type="csv")
        if uploaded_file is not None:
            st.session_state.df = pd.read_csv(uploaded_file)
            st.success(f"Загружено {len(st.session_state.df)} записей!")

    st.markdown("---")
    st.subheader("Модели")

    if st.button("🔄 Обучить модели", use_container_width=True):
        if st.session_state.df is not None:
            with st.spinner("Обучение моделей..."):
                # Обучаем модели классификации
                analyzer = SentimentAnalyzer()
                df_binary = st.session_state.df[st.session_state.df['sentiment'].notna()]

                if len(df_binary) > 0:
                    # Подготовка данных - ИСПРАВЛЕНО!
                    X_train, X_test, y_train, y_test = analyzer.prepare_data(
                        df_binary['text'].values, df_binary['sentiment'].values
                    )

                    # Обучение всех моделей
                    results, models = analyzer.train_models(X_train, y_train, X_test, y_test)
                    st.session_state.analyzer = analyzer

                    # Обучаем рекомендательную систему
                    rec_system = RecommendationSystem()
                    rec_system.build_content_based(st.session_state.df)
                    rec_system.build_user_based_cf(st.session_state.df)
                    st.session_state.rec_system = rec_system

                    st.success("Модели успешно обучены!")
                    log_action(st.session_state.user_id, "train_models", "success")

                    # Показываем результаты
                    st.subheader("📊 Результаты моделей")
                    results_df = pd.DataFrame(results).T
                    st.dataframe(results_df.style.format("{:.3f}"))
        else:
            st.warning("Сначала загрузите или сгенерируйте данные!")

# Основной контент
if st.session_state.df is not None:
    df = st.session_state.df

    # Вкладки
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Анализ отзывов",
        "Рекомендации",
        "Визуализации",
        "Кластеризация",
        "Админ-панель"
    ])

    # Вкладка 1: Анализ отзывов
    with tab1:
        st.header("Анализ тональности отзыва")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Проверка отзыва")
            review_text = st.text_area("Введите текст отзыва:", height=100)
            rating = st.slider("Оценка (1-5):", 1, 5, 4)

            if st.button("Предсказать тональность", type="primary"):
                if st.session_state.analyzer and review_text:
                    sentiment, confidence, proba = st.session_state.analyzer.predict_sentiment(review_text)

                    # Цветовая индикация
                    if sentiment == "Позитивный":
                        st.success(f"### {sentiment} 😊")
                    else:
                        st.error(f"### {sentiment} 😞")

                    st.metric("Уверенность", f"{confidence:.1%}")

                    # Добавляем в БД
                    sentiment_val = 1 if sentiment == "Позитивный" else 0
                    db.add_review(st.session_state.user_id, review_text, rating, "Новый товар", sentiment_val)
                    log_action(st.session_state.user_id, "predict_review", sentiment)

                    # Показываем вероятности
                    st.write("Вероятности классов:")
                    col_a, col_b = st.columns(2)
                    col_a.metric("Негатив", f"{proba[0]:.1%}")
                    col_b.metric("Позитив", f"{proba[1]:.1%}")
                else:
                    st.warning("Сначала обучите модели в боковой панели!")

        with col2:
            st.subheader("Статистика")

            # Топ-5 товаров по доле позитива
            if 'sentiment' in df.columns:
                product_positivity = df.groupby('product').agg({
                    'sentiment': lambda x: (sum(x) / len(x)) if len(x) > 0 else 0
                }).sort_values('sentiment', ascending=False).head(5)

                st.write("**Топ-5 товаров по доле позитива:**")
                for prod, pos_ratio in product_positivity.iterrows():
                    st.write(f"• {prod}: {pos_ratio['sentiment']:.1%}")

            # Топ-5 слов в негативных отзывах
            negative_texts = df[df['sentiment'] == 0]['text'].tolist() if 'sentiment' in df.columns else []
            if negative_texts:
                top_neg_words = get_top_words(negative_texts, 5)
                st.write("**Топ-5 слов в негативных отзывах:**")
                for word, count in top_neg_words:
                    st.write(f"• {word}: {count} раз(а)")

    # Вкладка 2: Рекомендации
    with tab2:
        st.header("Персональные рекомендации")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Рекомендации по товару")
            if st.session_state.rec_system:
                products = df['product'].unique()
                selected_product = st.selectbox("Выберите товар:", products)

                if st.button("Показать похожие товары"):
                    recs = st.session_state.rec_system.recommend_by_product(selected_product, top_n=3)
                    if recs:
                        st.write("**Рекомендуемые товары:**")
                        for prod, score in recs:
                            st.write(f"• {prod} (схожесть: {score:.2f})")
            else:
                st.info("Обучите модели в боковой панели для получения рекомендаций")

        with col2:
            st.subheader("Персонализированные рекомендации")
            if st.session_state.rec_system:
                try:
                    user_id_int = int(st.session_state.user_id[:4], 16) % 100 + 1
                    user_recs = st.session_state.rec_system.recommend_for_user(user_id_int, top_n=3)
                    if user_recs:
                        st.write("**Рекомендации для вас:**")
                        for prod, score in user_recs:
                            st.write(f"• {prod} (предполагаемый рейтинг: {score:.1f})")
                    else:
                        st.info("Оставьте больше отзывов для персонализированных рекомендаций!")
                except:
                    st.info("Добавьте свои отзывы через форму анализа!")
            else:
                st.info("Обучите модели для получения персонализированных рекомендаций")

    # Вкладка 3: Визуализации
    with tab3:
        st.header("Визуализация данных")

        # Сетка графиков
        col1, col2 = st.columns(2)

        with col1:
            fig1 = plot_rating_distribution(df)
            st.pyplot(fig1)
            plt.close(fig1)

            # Облако слов для позитивных отзывов
            positive_texts = df[df['sentiment'] == 1]['text'].tolist() if 'sentiment' in df.columns else []
            if positive_texts:
                fig_pos = create_sentiment_wordcloud(positive_texts, 'positive')
                if fig_pos:
                    st.pyplot(fig_pos)
                    plt.close(fig_pos)

        with col2:
            if len(df) > 0:
                fig2 = plot_daily_trends(df)
                st.plotly_chart(fig2, use_container_width=True)

            # Облако слов для негативных отзывов
            negative_texts = df[df['sentiment'] == 0]['text'].tolist() if 'sentiment' in df.columns else []
            if negative_texts:
                fig_neg = create_sentiment_wordcloud(negative_texts, 'negative')
                if fig_neg:
                    st.pyplot(fig_neg)
                    plt.close(fig_neg)

        # Статистика по товарам
        st.subheader("Статистика по товарам")
        fig3 = plot_product_stats(df)
        st.pyplot(fig3)
        plt.close(fig3)

        # Сравнение моделей
        if st.session_state.analyzer and st.session_state.analyzer.results:
            st.subheader("Сравнение моделей классификации")
            results_df = pd.DataFrame(st.session_state.analyzer.results).T
            st.dataframe(results_df.style.format("{:.3f}").background_gradient(cmap="Blues"))

            fig4 = plot_model_comparison(results_df)
            st.pyplot(fig4)
            plt.close(fig4)

    # Вкладка 4: Кластеризация
    with tab4:
        st.header("Кластеризация отзывов")

        if st.button("Выполнить кластеризацию"):
            with st.spinner("Кластеризация отзывов..."):
                clustering = ReviewClustering()
                texts = df['text'].tolist()
                sentiments = df['sentiment'].fillna(0).tolist()

                # KMeans кластеризация
                kmeans_labels, dbscan_labels, vectors = clustering.cluster_reviews(texts, n_clusters=5)

                # Информация о кластерах
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📌 KMeans кластеры")
                    kmeans_info = clustering.get_cluster_info(texts, kmeans_labels, sentiments)
                    for label, info in kmeans_info.items():
                        with st.expander(f"Кластер {label} ({info['size']} отзывов)"):
                            st.write(f"**Доля позитива:** {info['positive_ratio']:.1%}")
                            st.write("**Топ-10 слов:**")
                            for word, count in info['top_words']:
                                st.write(f"  - {word}: {count}")
                            st.write("**Примеры отзывов:**")
                            for ex in info['example_reviews'][:3]:
                                st.write(f"  - {ex[:100]}...")

                with col2:
                    st.subheader("🔵 DBSCAN кластеры")
                    dbscan_info = clustering.get_cluster_info(texts, dbscan_labels, sentiments)
                    for label, info in dbscan_info.items():
                        if label != -1:
                            with st.expander(f"Кластер {label} ({info['size']} отзывов)"):
                                st.write(f"**Доля позитива:** {info['positive_ratio']:.1%}")
                                st.write("**Топ-10 слов:**")
                                for word, count in info['top_words']:
                                    st.write(f"  - {word}: {count}")

                # Визуализация кластеров
                st.subheader("📊 Визуализация кластеров (PCA)")

                # Уменьшение размерности
                vectors_2d = clustering.reduce_dimensions(vectors, method='pca')

                fig_kmeans = plot_cluster_visualization(vectors_2d, kmeans_labels, "KMeans кластеризация")
                st.plotly_chart(fig_kmeans, use_container_width=True)

                log_action(st.session_state.user_id, "clustering", f"kmeans_clusters={len(kmeans_info)}")

    # Вкладка 5: Админ-панель
    with tab5:
        st.header("⚙️ Административная панель")

        # Пароль для входа
        if not st.session_state.authenticated:
            password = st.text_input("Введите пароль администратора:", type="password")
            if password == "admin123":
                st.session_state.authenticated = True
                st.success("Доступ разрешён!")
            else:
                st.warning("Введите пароль для доступа")
                st.stop()

        # Логи
        st.subheader("📋 Логи приложения")
        try:
            with open('app.log', 'r') as f:
                logs = f.readlines()[-50:]  # Последние 50 строк
                st.code(''.join(logs))
        except:
            st.info("Лог-файл не найден")

        # Отзывы из БД
        st.subheader("📝 Отзывы пользователей (SQLite)")
        user_reviews = db.get_all_reviews()
        if len(user_reviews) > 0:
            st.dataframe(user_reviews)
        else:
            st.info("Нет отзывов в базе данных")

        # Создание отчёта
        st.subheader("📄 Создание отчёта")
        if st.button("📸 Создать полный отчёт"):
            with st.spinner("Генерация отчёта..."):
                create_comprehensive_report(
                    df,
                    st.session_state.analyzer.results if st.session_state.analyzer else None,
                    fig=None,
                    save_path='student_report.png'
                )
                st.success("Отчёт сохранён как student_report.png")
                log_action(st.session_state.user_id, "generate_report", "success")

                # Показываем отчёт
                st.image('student_report.png', caption='Отчёт по анализу отзывов')

else:
    st.info("👈 Для начала работы загрузите или сгенерируйте данные в боковой панели")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "ML Продукт для анализа отзывов | Финальный проект | Оценка 5"
    "</div>",
    unsafe_allow_html=True
)