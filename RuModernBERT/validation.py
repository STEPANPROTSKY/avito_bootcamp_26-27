"""расчет F1 по категориям и Macro F1 по формуле задания"""

from data_io import NONE, VERTICALS


def f1_scores(rows, predictions, verbose=False):
    """считаем F1 по категориям и их среднее для таблицы результатов"""
    scores = {}
    for vertical in VERTICALS:
        actual = predicted = correct = 0
        for row, price in zip(rows, predictions, strict=True):
            if row["vertical"] != vertical:
                continue
            target = row["target"]
            actual += target != NONE
            predicted += price != NONE
            correct += price == target and target != NONE

        # два ответа NONE не влияют на метрику
        total = actual + predicted
        f1 = 2 * correct / total if total else 0.0
        scores[vertical] = f1
        if verbose:
            print(f"{vertical:10} T={actual:4} P={predicted:4} C={correct:4} F1={f1:.4f}")

    # у услуг и транспорта одинаковый вес, хотя количество цен в них разное
    scores["Macro F1"] = sum(scores.values()) / len(scores)
    if verbose:
        print(f"Macro F1 = {scores['Macro F1']:.4f}")
    return scores
