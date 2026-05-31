import logging
import re
from datetime import datetime

# Настройка логирования
logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def log_action(user_id, action, result):
    """Логирование действий пользователя"""
    logging.info(f"USER:{user_id} - ACTION:{action} - RESULT:{result}")


def mask_phone(phone):
    """Маскировка номера телефона"""
    if not phone:
        return phone
    phone_str = str(phone)
    if len(phone_str) >= 10:
        return phone_str[:4] + "***" + phone_str[-4:]
    return phone_str


def mask_name(name):
    """Маскировка имени"""
    if not name:
        return name
    name_str = str(name)
    if len(name_str) <= 3:
        return name_str[0] + "*" * (len(name_str) - 1)
    return name_str[:2] + "*" * (len(name_str) - 4) + name_str[-2:]


def mask_email(email):
    """Маскировка email"""
    if not email:
        return email
    parts = email.split('@')
    if len(parts) == 2:
        return parts[0][:2] + "***@" + parts[1]
    return email


def get_top_words(texts, n=5, exclude_words=None):
    """Получение топ-N самых частых слов"""
    from collections import Counter
    all_words = []
    exclude = exclude_words or ['товар', 'очень', 'этот', 'был', 'есть', 'все']

    for text in texts:
        words = str(text).lower().split()
        all_words.extend([w for w in words if len(w) > 3 and w not in exclude])

    counter = Counter(all_words)
    return counter.most_common(n)