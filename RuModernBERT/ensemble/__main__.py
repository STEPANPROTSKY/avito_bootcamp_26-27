"""сравнение моделей на val или запись итогового ответа ансамбля на test"""

import argparse
import csv
import os

from transformers import AutoTokenizer

from data_io import ANSWER_PATH, VERTICALS, read_rows, write_answer
from dialogue import DialogueEncoder
from predict import predict_offers
from reader import Reader, check_gpu
from validation import f1_scores
from . import RESULTS, WEIGHTS, final_price, vote


def predict_ensemble(rows, weights=WEIGHTS):
    """читаем диалоги один раз и получаем три ответа на каждый чат"""
    names = ("base", "fast", "full")
    for name in names:
        if not os.path.isfile(f"{weights}/{name}/model.safetensors"):
            raise FileNotFoundError(f"Нет весов в {weights}/{name}. Проверьте --weights или запустите python -m ensemble.train")

    tokenizer = AutoTokenizer.from_pretrained(f"{weights}/base")
    encoder = DialogueEncoder(tokenizer.backend_tokenizer)
    chats = [encoder.encode(row["messages"]) for row in rows]

    # на видеокарте одновременно находится только одна сеть
    offers = {}
    for name in names:
        model = Reader(f"{weights}/{name}").to("cuda")
        offers[name], _ = predict_offers(model, chats, encoder)
        del model

    answers = {name: [offer.text for offer in group] for name, group in offers.items()}
    # сравниваем обычное голосование и выбор с учетом торга на одних прогнозах
    triples = zip(offers["base"], offers["fast"], offers["full"], strict=True)
    answers["vote"] = list(map(vote, answers["base"], answers["fast"], answers["full"]))
    answers["ensemble"] = [final_price(group) for group in triples]
    return answers


def compare(rows, answers):
    """сравниваем все варианты на одних и тех же чатах val"""
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/validation.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", *VERTICALS, "Macro F1"])
        writer.writeheader()
        for name, predictions in answers.items():
            scores = f1_scores(rows, predictions)
            writer.writerow({"model": name, **scores})
            print(f"{name:20} Macro F1 = {scores['Macro F1']:.4f}")

    # показываем, сколько отдельных чатов стоит за изменением метрики
    changes = [
        (row["target"], before, after)
        for row, before, after in zip(rows, answers["vote"], answers["ensemble"], strict=True)
        if before != after
    ]
    fixed = sum(after == target for target, before, after in changes)
    lost = sum(before == target for target, before, after in changes)
    print(f"Изменено ответов {len(changes)}, исправлено ошибок {fixed}, новых ошибок {lost}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=WEIGHTS, help="папка с моделями base, fast и full")
    parser.add_argument("--test", action="store_true", help="сохранить прогноз ансамбля на test")
    args = parser.parse_args()
    check_gpu()
    rows = read_rows("test" if args.test else "val")
    answers = predict_ensemble(rows, args.weights)

    if args.test:
        write_answer(rows, answers["ensemble"], ANSWER_PATH)
    else:
        compare(rows, answers)


if __name__ == "__main__":
    main()
