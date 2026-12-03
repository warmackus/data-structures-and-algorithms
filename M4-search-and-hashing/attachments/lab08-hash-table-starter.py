#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-08 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab08-hash-table-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import string
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod.

    h(s) = (s[0]·P^(k-1) + s[1]·P^(k-2) + … + s[k-1]) mod mod,
    где s[i] — код символа (ord). Схема Горнера: остаток берётся на каждом
    шаге, чтобы не накапливать огромные числа. Даёт равномерное распределение
    ключей по бакетам при простом mod, несоизмеримом с P.
    """
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа.

    Все ключи с общим первым символом попадают в один бакет — используется
    в эксперименте с гистограммой длин цепочек как контрпример.
    """
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение) (отдельные цепочки).

    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
      2) сумма длин всех цепочек равна len(таблицы);
      3) ключи внутри таблицы не повторяются.
    Средняя сложность put/get/delete: O(1 + α), где α — коэффициент загрузки.
    """

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash — нужно в эксперименте,
        # где коэффициент загрузки задаётся вручную
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа.

        После вставки нового ключа при load_factor > max_load_factor
        вызвать _rehash(). Средняя сложность: O(1 + α).
        """
        bucket = self._buckets[self._bucket_index(key)]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет."""
        bucket = self._buckets[self._bucket_index(key)]
        for k, v in bucket:
            if k == key:
                return v
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError."""
        bucket = self._buckets[self._bucket_index(key)]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары."""
        old_buckets = self._buckets
        self._buckets = [[] for _ in range(len(old_buckets) * 2)]
        self._size = 0
        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы (см. docstring HashTable)."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            expect(table._hash_fn(key, n_buckets) == i,
                   f"ключ {key!r} лежит не в своём бакете")
            expect(key not in seen, f"ключ {key!r} встречается дважды")
            seen.add(key)
    expect(sum(table.chain_lengths()) == len(table),
           "сумма длин цепочек не равна размеру таблицы")


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def check_poly_hash() -> None:
    """Полиномиальный хеш: детерминизм, диапазон, разные ключи — разные хеши
    в большинстве случаев."""
    expect(poly_hash("abc", 101) == poly_hash("abc", 101), "poly_hash недетерминирован")
    for _ in range(100):
        h = poly_hash("hello", 97)
        expect(0 <= h < 97, f"poly_hash вне диапазона: {h}")
    # разные ключи в основном должны давать разные хеши
    hashes = {poly_hash(k, 1009) for k in
              ("aaaa", "aaab", "aaba", "abaa", "baaa", "bbbb")}
    expect(len(hashes) >= 5, f"poly_hash даёт мало разных значений: {hashes}")


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    check_poly_hash()

    t = HashTable()
    expect(len(t) == 0, "новая таблица не пуста")
    expect(t.get("нет") is None, "get отсутствующего ключа не вернул default")
    t.put("a", 1)
    t.put("a", 2)  # обновление значения, а не дубликат
    expect(len(t) == 1 and t.get("a") == 2, "обновление существующего ключа")
    t.delete("a")
    expect(len(t) == 0, "после delete размер не 0")
    try:
        t.delete("a")
    except KeyError:
        pass
    else:
        raise SelfCheckError("delete отсутствующего ключа обязан дать KeyError")

    # rehash: после массовой вставки α не превышает порога, ключи не теряются
    t = HashTable()
    rng = random.Random(0)
    for key in random_keys(rng, 100):
        t.put(key, 0)
    expect(len(t) == 100, f"после 100 вставок размер = {len(t)}")
    expect(t.load_factor <= t._max_load_factor,
           f"α = {t.load_factor} > {t._max_load_factor} после rehash")
    check_invariants(t)

    # сверка с dict на последовательности случайных операций
    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            expect(t.get(key, -1) == etalon.get(key, -1),
                   f"get({key!r}) расходится с dict")
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        expect(len(t) == len(etalon),
               f"len: HashTable={len(t)}, dict={len(etalon)}")
    check_invariants(t)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, out_dir: Path,
                            n_keys: int = 2000, capacity: int = 512) -> dict:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    results: dict = {}
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        # ёмкость фиксирована (rehash отключён), чтобы гистограммы были сравнимы
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        results[name] = lengths
        print(f"{name}: max цепочка = {max(lengths)}, "
              f"пустых бакетов = {lengths.count(0)} из {capacity}")

    # гистограмма
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — гистограмма пропущена")
        return results

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, lengths) in zip(axes, results.items()):
        ax.hist(lengths, bins=range(0, max(lengths) + 2), align="left",
                edgecolor="black")
        ax.set_xlabel("длина цепочки")
        ax.set_ylabel("число бакетов")
        ax.set_title(f"{name}: распределение длин цепочек")
        ax.grid(True, linewidth=0.3)
    fig.tight_layout()
    out_path = out_dir / "lab08_chains.png"
    fig.savefig(out_path, dpi=150)
    print(f"Гистограмма сохранена: {out_path}")
    return results


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096  # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000  # число операций get в одном замере
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int, out_dir: Path) -> dict:
    """Среднее время get при разных α + сравнение со встроенным dict."""
    rng = random.Random(seed)
    print("\nсреднее время get, мкс/операция:")
    results: dict[str, list[tuple[float, float, float]]] = {"get": []}
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        t_table = bench(probe_table) / N_PROBES * 1e6
        t_dict = bench(probe_dict) / N_PROBES * 1e6
        results["get"].append((alpha, t_table, t_dict))
        print(f"  α={alpha:>4}  HashTable={t_table:8.3f}  dict={t_dict:8.3f}")

    # график «время от α»
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — график пропущен")
        return results

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    alphas = [a for a, _, _ in results["get"]]
    ax.plot(alphas, [t for _, t, _ in results["get"]], marker="o", label="HashTable")
    ax.plot(alphas, [t for _, _, t in results["get"]], marker="s", label="dict")
    ax.set_xlabel("коэффициент загрузки α")
    ax.set_ylabel("время get, мкс")
    ax.set_title("Время get от коэффициента загрузки")
    ax.grid(True, linewidth=0.3)
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "lab08_time_vs_alpha.png"
    fig.savefig(out_path, dpi=150)
    print(f"График сохранён: {out_path}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")

    # Дефолт: reports/<labNN>/ в корне репозитория.
    default_out = (Path(__file__).resolve().parent.parent.parent
                   / "reports"
                   / Path(__file__).stem.split("-")[0])
    ap.add_argument("--out", type=Path, default=default_out,
                    help="каталог для графиков (по умолчанию reports/<labNN>)")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    chain_length_experiment(seed, args.out)
    run_benchmarks(seed, args.out)


if __name__ == "__main__":
    main()