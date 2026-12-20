"""оценка и прогноз одной модели для сравнения с ансамблем"""

import argparse
import os

import torch
from transformers import AutoTokenizer

from data_io import MODEL_DIR, ROOT, read_rows, write_answer
from dialogue import DialogueEncoder
from preparation import batches, make_batch
from reader import Reader, check_gpu, price_loss
from validation import f1_scores


@torch.no_grad()
def predict_offers(model, dialogues, encoder):
    """запоминаем реплику для каждой цены и считаем ошибку на размеченных чатах"""
    model.eval()
    answers = [None] * len(dialogues)
    loss_sum = 0.0
    count = 0
    for indices in batches(dialogues):
        examples = [dialogues[i] for i in indices]
        batch = make_batch(examples, encoder, "cuda")
        scores = model(batch)

        # при подсчете ошибки каждый чат имеет одинаковый вес независимо от размера пакета
        valid = [i for i, chat in enumerate(examples) if chat.target is not None]
        if valid:
            labeled = [examples[i] for i in valid]
            loss_sum += price_loss(scores[valid], labeled).item() * len(valid)
            count += len(valid)

        # для F1 нужны ответы на все чаты, включая чаты без точных границ цены
        for i, values in zip(indices, scores.tolist(), strict=True):
            answers[i] = dialogues[i].decode_offer(values)

    mean_loss = loss_sum / count if count else None
    return answers, mean_loss


def predict(model, dialogues, encoder):
    """для оценки одной сети достаточно текста ответа и средней ошибки"""
    offers, loss = predict_offers(model, dialogues, encoder)
    return [offer.text for offer in offers], loss


def main():
    """по умолчанию считаем качество на val, для test записываем и проверяем файл"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=MODEL_DIR, help="папка с обученной моделью и токенизатором")
    parser.add_argument("--test", action="store_true", help="сохранить прогноз одной модели в results/single/answer.csv")
    args = parser.parse_args()
    if not os.path.isfile(f"{args.weights}/model.safetensors"):
        raise FileNotFoundError(f"Нет весов в {args.weights}. Укажите --weights weights/base или запустите fit.py")
    check_gpu()
    model = Reader(args.weights).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.weights)
    encoder = DialogueEncoder(tokenizer.backend_tokenizer)
    rows = read_rows("test" if args.test else "val")
    dialogues = [encoder.encode(row["messages"]) for row in rows]
    answers, _ = predict(model, dialogues, encoder)

    if args.test:
        # прогноз одной сети храним отдельно от итогового ответа ансамбля
        write_answer(rows, answers, f"{ROOT}/results/single/answer.csv")
    else:
        f1_scores(rows, answers, verbose=True)


if __name__ == "__main__":
    main()
