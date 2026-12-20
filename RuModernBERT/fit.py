"""обучение на train и выбор лучшей эпохи по Macro F1 на val"""

import argparse
import os
import random

import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_io import MODEL_DIR, ROOT, read_rows
from dialogue import DialogueEncoder
from predict import predict
from preparation import batches, labeled_dialogues, make_batch
from reader import Reader, check_gpu, price_loss
from report import save_report
from validation import f1_scores

# если исходная модель уже есть на диске, обучение можно запустить без интернета
BASE_MODEL = f"{ROOT}/.cache/modernbert"
if not os.path.isdir(BASE_MODEL):
    BASE_MODEL = "MTSAIR/RuModernBertBaseTripleMerge"

SEED = 123
LEARNING_RATE = 0.00002
EPOCHS = 3


def setup_training(steps_per_epoch, rate):
    """для всех запусков используем одно расписание на три эпохи"""
    torch.manual_seed(SEED)
    model = Reader(BASE_MODEL).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    total_steps = EPOCHS * steps_per_epoch
    # первые 10% шагов скорость обучения растет, затем плавно снижается
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    return model, optimizer, scheduler


def train_epoch(model, dialogues, groups, encoder, optimizer, scheduler, epoch):
    """один раз проходим по обучающим чатам и обновляем веса после каждого пакета"""
    model.train()
    # меняем только порядок пакетов, порядок сообщений внутри чата сохраняем
    order = groups.copy()
    random.Random(SEED + epoch - 1).shuffle(order)
    for step, indices in enumerate(order, start=1):
        examples = [dialogues[i] for i in indices]
        batch = make_batch(examples, encoder, "cuda")

        optimizer.zero_grad()
        scores = model(batch)
        loss = price_loss(scores, examples)

        # ограничиваем общую норму градиентов для устойчивости обучения
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step % 250 == 0 or step == len(groups):
            print(f"Шаг {step} из {len(groups)}, ошибка на пакете {loss.item():.4f}")


def measure(model, rows, dialogues, encoder):
    """считаем ошибку и F1 на всей выборке с весами конца эпохи"""
    answers, loss = predict(model, dialogues, encoder)
    scores = f1_scores(rows, answers)
    macro = scores.pop("Macro F1")
    return {"loss": loss, "macro_f1": macro, **scores}


def main():
    """после каждой эпохи сравниваем train и val и сохраняем лучшую модель"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    check_gpu()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    encoder = DialogueEncoder(tokenizer.backend_tokenizer)
    train_rows = read_rows("train")
    val_rows = read_rows("val")
    train_chats = labeled_dialogues(train_rows, encoder)
    val_chats = labeled_dialogues(val_rows, encoder)

    # для обучения нужны точные границы цены, у NONE обе границы равны нулю
    dialogues = [chat for chat in train_chats if chat.target is not None]
    print(f"Для обучения подходит {len(dialogues)} из {len(train_rows)} чатов")

    groups = batches(dialogues)
    model, optimizer, scheduler = setup_training(len(groups), LEARNING_RATE)
    best_f1 = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        print(f"Эпоха {epoch} из {EPOCHS}")
        train_epoch(model, dialogues, groups, encoder, optimizer, scheduler, epoch)

        train = measure(model, train_rows, train_chats, encoder)
        val = measure(model, val_rows, val_chats, encoder)
        for split, metrics in [("train", train), ("val", val)]:
            history.append({"epoch": epoch, "split": split, **metrics})
            print(f"{split:5} loss = {metrics['loss']:.4f}   Macro F1 = {metrics['macro_f1']:.4f}")

        # сохраняем веса по качеству на val, даже если на train ошибка еще снижается
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            model.reader.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"Сохранена модель эпохи {epoch}")
        save_report(history)


if __name__ == "__main__":
    main()
