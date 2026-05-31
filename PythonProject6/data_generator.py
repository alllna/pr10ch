import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_extended_dataset(n_samples=2000):
    """Генерация расширенного датасета отзывов (2000+ записей)"""

    positive_reviews = [
        "отлично", "замечательно", "супер", "рекомендую", "лучший",
        "качество отличное", "доволен", "прекрасно", "великолепно", "нравится",
        "отличная покупка", "очень доволен", "превосходно", "качество на высоте",
        "буду заказывать ещё", "лучшее соотношение цена-качество", "работает отлично"
    ]

    negative_reviews = [
        "ужасно", "плохо", "разочарован", "не рекомендую", "брак",
        "качество плохое", "ужасное качество", "не работает", "деньги на ветер", "кошмар",
        "полный отстой", "испорченное настроение", "верните деньги", "не соответствует описанию",
        "разочарование полное", "хуже некуда", "зря потратил деньги"
    ]

    neutral_reviews = [
        "нормальный товар", "среднее качество", "так себе", "ничего особенного",
        "за свои деньги нормально", "обычный товар", "не хуже других", "пойдет"
    ]

    products = ["Смартфон X10", "Ноутбук Pro", "Наушники AirBuds", "Смарт-часы Watch",
                "Планшет Tab", "Фотоаппарат Zoom", "Колонка Sound", "Робот-пылесос Clean",
                "Фитнес-браслет Band", "Монитор Vision"]

    data = []
    user_ids = list(range(1, 101))  # 100 уникальных пользователей

    for i in range(n_samples):
        rating = np.random.choice([1, 2, 3, 4, 5], p=[0.08, 0.12, 0.2, 0.3, 0.3])

        if rating >= 4:
            text = np.random.choice(positive_reviews)
            sentiment = 1
        elif rating <= 2:
            text = np.random.choice(negative_reviews)
            sentiment = 0
        else:
            text = np.random.choice(neutral_reviews)
            sentiment = 0 if np.random.random() < 0.5 else 1  # нейтральные относим случайно

        user_id = np.random.choice(user_ids)

        data.append({
            'id': i,
            'text': text,
            'rating': rating,
            'sentiment': sentiment,
            'date': datetime.now() - timedelta(days=np.random.randint(0, 180)),
            'product': np.random.choice(products),
            'user_id': user_id,
            'user_name': f"Пользователь_{user_id}",
            'phone': f"+7{np.random.randint(900, 999)}{np.random.randint(1000000, 9999999)}",
            'email': f"user{user_id}@example.com"
        })

    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    return df


if __name__ == "__main__":
    df = generate_extended_dataset(2000)
    print(f"Сгенерировано {len(df)} записей")
    print(df.head())
    df.to_csv('reviews_dataset.csv', index=False)