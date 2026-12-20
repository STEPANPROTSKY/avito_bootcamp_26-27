"""собираем чаты похожей длины в один пакет, длинные чаты делим на окна"""

from typing import NamedTuple

import torch

WINDOW = 510  # еще две позиции нужны для служебных токенов
OVERLAP = 128
MAX_CHATS = 32
MAX_TOKENS = 4096


def labeled_dialogues(rows, encoder):
    """сохраняем все чаты для расчета F1, даже если цена не совпала с границами токенов"""
    return [encoder.encode(row["messages"], row["target"]) for row in rows]


def chunks(length):
    """возвращаем границы окна и границы участка, который войдет в общий прогноз"""
    start = 0
    while True:
        end = min(start + WINDOW, length)
        # сеть видит все 128 общих токенов в обоих окнах
        # оценки первых 64 берем из левого окна, остальных 64 из правого
        left = start + OVERLAP // 2 if start > 0 else start
        right = end - OVERLAP // 2 if end < length else end
        yield start, end, left, right
        if end == length:
            return
        start = end - OVERLAP


def batches(dialogues, *, longest_first=True):
    """группируем номера чатов так, чтобы все окна одного чата попали в один пакет"""
    # у чатов похожей длины меньше пустых позиций при выравнивании
    order = sorted(range(len(dialogues)), key=lambda i: len(dialogues[i].tokens), reverse=longest_first)
    groups = []
    group = []
    windows = width = 0
    for i in order:
        length = len(dialogues[i].tokens)
        count = sum(1 for _ in chunks(length))
        # при добавлении более длинного чата увеличится ширина всего пакета
        chat_width = min(length, WINDOW) + 2
        limit_reached = (windows + count) * max(width, chat_width) > MAX_TOKENS
        if group and (len(group) == MAX_CHATS or limit_reached):
            groups.append(group)
            group = []
            windows = width = 0
        width = max(width, chat_width)
        group.append(i)
        windows += count

    if group:
        groups.append(group)
    return groups


class Batch(NamedTuple):
    """данные для одного вызова модели и карта позиций для сборки ответов"""

    # в input_ids одна строка на окно, в positions и buyer_ids одна строка на чат
    input_ids: torch.Tensor
    positions: torch.Tensor
    buyer_ids: torch.Tensor


def make_batch(dialogues, encoder, device):
    """выравниваем окна по длине и запоминаем, где искать оценку каждого токена"""
    # width учитывает служебные токены окна, longest учитывает весь длинный диалог
    width = min(max(len(d.tokens) for d in dialogues), WINDOW) + 2
    longest = max(len(d.offsets) for d in dialogues)
    inputs, positions, buyers = [], [], []

    for dialogue in dialogues:
        # сохраняем, где в общем списке окон лежит каждый токен чата
        indices = [0]
        for start, end, left, right in chunks(len(dialogue.tokens)):
            # пропускаем все предыдущие окна и служебный токен в начале этого окна
            first_token = len(inputs) * width + 1
            # вычитаем start, чтобы перейти от номера токена в чате к номеру внутри окна
            indices.extend(range(first_token + left - start, first_token + right - start))
            tokens = [encoder.bos, *dialogue.tokens[start:end], encoder.sep]
            inputs.append(tokens + [0] * (width - len(tokens)))

        # дополняем короткие чаты нулями, выбирать цену из этих позиций нельзя
        padding = [0] * (longest - len(indices))
        positions.append(indices + padding)
        buyers.append(dialogue.buyer_ids + padding)

    return Batch(
        input_ids=torch.tensor(inputs, device=device),
        positions=torch.tensor(positions, device=device),
        buyer_ids=torch.tensor(buyers, device=device),
    )
