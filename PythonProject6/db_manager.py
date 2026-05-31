import sqlite3
import pandas as pd
from datetime import datetime


class DatabaseManager:
    def __init__(self, db_path='reviews.db'):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Инициализация базы данных"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                text TEXT NOT NULL,
                rating INTEGER CHECK(rating >= 1 AND rating <= 5),
                product TEXT NOT NULL,
                sentiment INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_sessions (
                user_id TEXT PRIMARY KEY,
                first_seen TIMESTAMP,
                last_seen TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def add_review(self, user_id, text, rating, product, sentiment=None):
        """Добавление нового отзыва"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO reviews (user_id, text, rating, product, sentiment, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, text, rating, product, sentiment, datetime.now()))

        conn.commit()
        review_id = cursor.lastrowid
        conn.close()
        return review_id

    def get_user_reviews(self, user_id):
        """Получение отзывов пользователя"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(
            "SELECT * FROM reviews WHERE user_id = ? ORDER BY created_at DESC",
            conn, params=(user_id,)
        )
        conn.close()
        return df

    def get_all_reviews(self):
        """Получение всех отзывов"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM reviews ORDER BY created_at DESC", conn)
        conn.close()
        return df

    def get_product_stats(self):
        """Статистика по товарам"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query('''
            SELECT 
                product,
                COUNT(*) as review_count,
                AVG(rating) as avg_rating,
                SUM(CASE WHEN sentiment = 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) as positive_ratio
            FROM reviews 
            WHERE sentiment IS NOT NULL
            GROUP BY product
            ORDER BY review_count DESC
        ''', conn)
        conn.close()
        return df

    def update_session(self, user_id):
        """Обновление сессии пользователя"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT OR REPLACE INTO user_sessions (user_id, first_seen, last_seen)
            VALUES (?, COALESCE((SELECT first_seen FROM user_sessions WHERE user_id = ?), ?), ?)
        ''', (user_id, user_id, datetime.now(), datetime.now()))

        conn.commit()
        conn.close()