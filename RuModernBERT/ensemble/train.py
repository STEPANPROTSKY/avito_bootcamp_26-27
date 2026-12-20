"""обучение трех моделей ансамбля только на train"""

from transformers import AutoTokenizer

from data_io import read_rows
from dialogue import DialogueEncoder
from fit import BASE_MODEL, EPOCHS, LEARNING_RATE, setup_training, train_epoch
from preparation import batches, labeled_dialogues
from reader import check_gpu
from . import WEIGHTS


def train_member(name, dialogues, encoder, epochs, rate, longest_first=True):
    """начинаем каждый запуск с исходных весов RuModernBERT"""
    groups = batches(dialogues, longest_first=longest_first)
    model, optimizer, scheduler = setup_training(len(groups), rate)
    for epoch in range(1, epochs + 1):
        print(f"{name}   эпоха {epoch} из {epochs}")
        train_epoch(model, dialogues, groups, encoder, optimizer, scheduler, epoch)

    model.reader.save_pretrained(f"{WEIGHTS}/{name}")


def main():
    check_gpu()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    encoder = DialogueEncoder(tokenizer.backend_tokenizer)
    chats = labeled_dialogues(read_rows("train"), encoder)
    dialogues = [chat for chat in chats if chat.target is not None]

    train_member("base", dialogues, encoder, epochs=1, rate=LEARNING_RATE)
    tokenizer.save_pretrained(f"{WEIGHTS}/base")
    train_member("fast", dialogues, encoder, epochs=1, rate=0.00003, longest_first=False)
    train_member("full", dialogues, encoder, epochs=EPOCHS, rate=LEARNING_RATE)


if __name__ == "__main__":
    main()
