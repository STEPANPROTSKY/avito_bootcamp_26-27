"""чтение диалогов и запись ответов в формате задания"""

import csv
import json
import os

# находим корень проекта независимо от папки запуска
ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = f"{ROOT}/.cache/model"
ANSWER_PATH = f"{ROOT}/answer.csv"
NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_rows(split):
    """читаем train, val или test и преобразуем поле payload в список сообщений"""
    path = f"{ROOT}/data/{split}.csv"
    # csv сохраняет идентификаторы строками, поэтому 007 не превращается в 7
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    return rows


def write_answer(rows, predictions, path):
    """записываем по одному ответу на каждый chat_id в порядке исходных строк"""
    ids = [row["chat_id"] for row in rows]
    if len(set(ids)) != len(ids) or len(predictions) != len(ids):
        raise ValueError("Нужен один ответ на каждый уникальный chat_id")
    if any(not price.strip() for price in predictions):
        raise ValueError("Пустое предсказание")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        # если внутри цены есть запятая, csv сам заключит значение в кавычки
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ids, predictions, strict=True))

    count = check_answer(path, rows)
    print(f"Проверено {count} ответов в {path}")


def check_answer(path, rows):
    """сверяем файл ответов с test и возвращаем число проверенных диалогов"""
    chats = {row["chat_id"]: row for row in rows}
    if len(chats) != len(rows):
        raise ValueError("Повторяется идентификатор в test.csv")

    seen = set()
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Неверный заголовок")
        for fields in reader:
            if len(fields) != 2:
                raise ValueError(f"В строке {reader.line_num} ожидается два поля")
            chat_id, price = fields
            if chat_id not in chats or chat_id in seen:
                raise ValueError(f"Неизвестный или повторный chat_id {chat_id}")
            seen.add(chat_id)
            if not price.strip():
                raise ValueError(f"Пустой ответ в чате {chat_id}")
            # сверяем написание с репликами покупателя, правильность выбора оценит Stepik
            if price != NONE and not any(
                price in msg["text"] for msg in chats[chat_id]["messages"] if not msg["side"]
            ):
                raise ValueError(f"Цена не найдена у покупателя в чате {chat_id}")
    if len(seen) != len(chats):
        raise ValueError(f"Проверено {len(seen)} чатов из {len(chats)}")
    return len(seen)


if __name__ == "__main__":
    count = check_answer(ANSWER_PATH, read_rows("test"))
    print(f"Заголовок и идентификаторы верны. Проверено ответов {count}")
