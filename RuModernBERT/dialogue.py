"""как превратить чат в токены и вернуть цену в исходной записи"""

from dataclasses import dataclass
from typing import NamedTuple

from data_io import NONE


class Offer(NamedTuple):
    """сохраняем цену и номер реплики, где ее нашла модель"""

    text: str
    message_id: int


def format_chat(messages):
    """собираем текст разговора и отмечаем, из какой реплики взят каждый символ"""
    parts = []
    buyer_ids = []
    for number, message in enumerate(messages, start=1):
        role = "Продавец: " if message["side"] else "Покупатель: "
        if number > 1:
            role = "\n" + role

        text = message["text"]
        parts.extend([role, text])
        # ноль запрещает выбирать цену из подписи автора и слов продавца
        buyer_ids.extend([0] * len(role))
        buyer_message = 0 if message["side"] else number
        buyer_ids.extend([buyer_message] * len(text))
    return "".join(parts), buyer_ids


@dataclass
class Dialogue:
    """храним исходный текст и связь между токенами, символами и репликами"""

    text: str
    tokens: list[int]
    # по offsets[i] можно вырезать текст токена i из исходной строки
    offsets: list[tuple[int, int]]
    # номер реплики покупателя для каждого токена, ноль для остальных позиций
    buyer_ids: list[int]
    # обе границы входят в ответ, например (13, 14) для «10 тысяч» в чате 48469896110
    target: tuple[int, int] | None = None

    def find_target(self, price):
        """находим первое точное совпадение цены в одной реплике покупателя"""
        if price == NONE:
            # покупатель не предложил цену, обе границы указывают на позицию ноль
            return (0, 0)

        # left и right считаем в токенах, start и end в символах исходного текста
        for left, (start, _) in enumerate(self.offsets):
            message_id = self.buyer_ids[left]
            if message_id == 0 or not self.text.startswith(price, start):
                continue

            end = start + len(price)
            # цена вроде «10 тысяч» может занимать несколько токенов
            for right in range(left, len(self.offsets)):
                token_start, token_end = self.offsets[right]
                if token_start == token_end:
                    # между двумя пробелами бывает пустой токен
                    continue
                if self.buyer_ids[right] != message_id or token_end > end:
                    break
                if token_end == end:
                    return (left, right)
        # цена есть в разметке, но ее нельзя выделить целыми токенами
        return None

    def fragment(self, left, right):
        """возвращаем исходную запись между первым и последним токенами цены"""
        if (left, right) == (0, 0):
            return NONE
        start = self.offsets[left][0]
        end = self.offsets[right][1]
        return self.text[start:end]

    def decode_offer(self, scores):
        """выбираем пару границ с наибольшей суммой оценок внутри одной реплики"""
        # если ни одна пара не наберет больше нуля, вернем NONE
        best_span = (0, 0)
        best_score = 0
        left = 0

        for right, message_id in enumerate(self.buyer_ids):
            if message_id == 0:
                continue

            start_score, end_score = scores[right]
            # в новой реплике ищем начало заново, чтобы не склеить две суммы
            if self.buyer_ids[left] != message_id or start_score > scores[left][0]:
                left = right

            # для текущего конца достаточно проверить лучшее начало слева
            score = scores[left][0] + end_score
            if score > best_score:
                best_score = score
                best_span = (left, right)

        left, right = best_span
        return Offer(self.fragment(left, right), self.buyer_ids[left])


class DialogueEncoder:
    """подготавливаем диалоги для обучения и прогноза одним токенизатором"""

    def __init__(self, tokenizer):
        """сохраняем токенизатор и номера служебных токенов"""
        self.tokenizer = tokenizer
        # делением длинных чатов и выравниванием длины занимается preparation.py
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.bos = self.tokenizer.token_to_id("<s>")
        self.sep = self.tokenizer.token_to_id("</s>")

    def encode(self, messages, price=None):
        """переводим сообщения в токены и при обучении находим границы известной цены"""
        text, owners = format_chat(messages)
        encoded = self.tokenizer.encode(text, add_special_tokens=False)

        # в offsets и buyer_ids позиция ноль означает NONE, первый токен имеет номер 1
        offsets = [(0, 0), *encoded.offsets]
        buyer_ids = []
        for start, end in offsets:
            # оба края токена должны принадлежать одной реплике
            if start < end and owners[start] == owners[end - 1]:
                buyer_ids.append(owners[start])
            else:
                buyer_ids.append(0)

        dialogue = Dialogue(text, encoded.ids, offsets, buyer_ids)
        # при прогнозе price равен None, а строка "NONE" в train является разметкой
        if price is not None:
            dialogue.target = dialogue.find_target(price)
        return dialogue
