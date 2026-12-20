"""голосование трех версий RuModernBERT"""

from decimal import Decimal

from data_io import NONE, ROOT

WEIGHTS = f"{ROOT}/.cache/ensemble"
RESULTS = f"{ROOT}/results/ensemble"


def vote(base, fast, full):
    """выбираем ответ большинства, при трех разных ответах доверяем основной модели"""
    # только совпадение двух других моделей может изменить ответ base
    # сравниваем строки целиком, NONE участвует наравне с ценой
    return fast if fast == full else base


def amount(text):
    """переводим понятные записи в числа только для сравнения двух цен"""
    value = "".join(text.lower().split()).rstrip(".")
    for currency in ("рублей", "рубля", "руб", "₽", "р"):
        if value.endswith(currency):
            value = value.removesuffix(currency).rstrip(".")
            break

    # например, после удаления валюты в «830 т.р.» остается «830т»
    units = {"тысяч": 1000, "тыс": 1000, "т": 1000, "к": 1000, "k": 1000, "млн": 1000000}
    multiplier = 1
    for unit, factor in units.items():
        if value.endswith(unit):
            value = value.removesuffix(unit)
            multiplier = factor
            break

    # пропускаем диапазоны, словесные цены и неоднозначные записи вроде «1.500»
    whole, separator, fraction = value.replace(",", ".").partition(".")
    if not whole.isdecimal():
        return None
    if separator and (not fraction.isdecimal() or len(fraction) > 2):
        return None
    return Decimal(whole + separator + fraction) * multiplier


def final_price(offers):
    """проверяем, повысил ли покупатель цену в следующей реплике"""
    prices = [offer.text for offer in offers]
    majority = vote(*prices)
    if NONE in prices or len(set(prices)) != 2:
        return majority

    # другая сумма должна встретиться позже обоих предложений большинства
    latest = max(offers, key=lambda offer: offer.message_id)
    if any(offer.text == majority and offer.message_id == latest.message_id for offer in offers):
        return majority

    # большой скачок может означать другую единицу измерения или другой товар
    first = amount(majority)
    last = amount(latest.text)
    if first is not None and last is not None and first < last <= 2 * first:
        return latest.text
    return majority
