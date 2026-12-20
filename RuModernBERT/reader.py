"""поиск начала и конца цены с помощью RuModernBERT"""

import torch
from torch.nn import functional as F
from transformers import AutoModelForQuestionAnswering


def check_gpu():
    """проверяем поддержку формата чисел, который используем для экономии памяти"""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Нужна видеокарта CUDA с поддержкой bfloat16")


class Reader(torch.nn.Module):
    """получаем две оценки для каждого токена и собираем их по диалогам"""

    def __init__(self, source):
        """загружаем сеть по имени модели или из папки с результатом обучения"""
        super().__init__()
        self.reader = AutoModelForQuestionAnswering.from_pretrained(
            source, attn_implementation="sdpa", classifier_dropout=0.0,
        )

    def forward(self, batch):
        """при вызове model(batch) возвращаем оценки начала и конца для каждого чата"""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # маска скрывает нули, добавленные при выравнивании длины окон
            output = self.reader(input_ids=batch.input_ids, attention_mask=batch.input_ids != 0)
        # последняя ось хранит пару оценок, сначала для начала цены, затем для конца
        scores = torch.stack([output.start_logits, output.end_logits], dim=-1).float()
        return merge_windows(scores, batch)


def merge_windows(scores, batch):
    """собираем окна в исходном порядке и оставляем по одной паре оценок на токен"""
    # в каждом окне сравниваем оценки с ответом NONE в нулевой позиции
    relative = scores - scores[:, :1]
    # разворачиваем окна в один список и выбираем позиции, записанные в make_batch
    per_chat = relative.flatten(0, 1)[batch.positions]

    # цену можно выбрать у покупателя или вернуть NONE
    allowed = batch.buyer_ids != 0
    allowed[:, 0] = True
    # очень низкая оценка исключает слова продавца, подписи и пустые позиции
    return per_chat.masked_fill(~allowed.unsqueeze(-1), -1e4)


def price_loss(scores, dialogues):
    """сравниваем предсказанные границы с разметкой и усредняем две ошибки"""
    targets = torch.tensor([d.target for d in dialogues], device=scores.device)
    # в «10 тысяч» сеть должна найти начало «10» и конец «тысяч»
    # для чата без цены правильная позиция в обоих случаях равна нулю
    start_loss = F.cross_entropy(scores[:, :, 0], targets[:, 0])
    end_loss = F.cross_entropy(scores[:, :, 1], targets[:, 1])
    return (start_loss + end_loss) / 2
