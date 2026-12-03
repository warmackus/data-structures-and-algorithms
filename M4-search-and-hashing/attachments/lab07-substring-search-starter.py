#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-07 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию. Сложность: O(n·m) худший, O(n) средний.

    Эталон для сверки остальных алгоритмов: прост настолько, что в его
    корректности легко убедиться. Считайте каждое сравнение символов.
    """
    occurrences: list[int] = []
    comparisons = 0
    n, m = len(text), len(pattern)
    if m == 0:
        return occurrences, 0
    for i in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(i)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения: O(m).
    """
    m = len(pattern)
    pi = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = pi[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта. Сложность: O(n + m).

    После найденного вхождения продолжайте по префикс-функции —
    перекрывающиеся вхождения не должны теряться.
    """
    occurrences: list[int] = []
    comparisons = 0
    m = len(pattern)
    if m == 0:
        return occurrences, 0
    pi = prefix_function(pattern)
    k = 0
    for i, ch in enumerate(text):
        while k > 0 and ch != pattern[k]:
            comparisons += 1
            k = pi[k - 1]
        comparisons += 1
        if ch == pattern[k]:
            k += 1
        if k == m:
            occurrences.append(i - m + 1)
            k = pi[k - 1]
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Сложность: средний O(n + m), худший O(n·m) при коллизиях.
    """
    occurrences: list[int] = []
    comparisons = 0
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return occurrences, 0
    # base^(m-1) mod mod — для удаления старшего символа окна
    high_power = pow(base, m - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod
    for i in range(n - m + 1):
        if window_hash == pattern_hash:
            # хеши совпали — обязательная посимвольная проверка
            j = 0
            while j < m:
                comparisons += 1
                if text[i + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(i)
        if i < n - m:
            window_hash = ((window_hash - ord(text[i]) * high_power) * base
                           + ord(text[i + m])) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    table: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        table[ch] = i
    return table


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по эвристике
    плохого символа (сдвиг всегда не меньше 1).

    Эвристика хорошего суффикса — дополнительное требование уровня «10»
    рубрики; добавьте её отдельной таблицей и берите максимум сдвигов.
    Сложность: средний O(n/m), худший O(n·m).
    """
    occurrences: list[int] = []
    comparisons = 0
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return occurrences, 0
    bad = bad_char_table(pattern)
    i = 0
    while i <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(i)
            # после найденного вхождения сдвигаем на 1 для перекрывающихся
            i += 1
        else:
            shift = j - bad.get(text[i + j], -1)
            i += max(1, shift)
    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def check_boundary_and_prefix() -> None:
    """Эталон и префикс-функция на классических примерах."""
    expect(reference_occurrences("aaaa", "aa") == [0, 1, 2], "эталон: перекрытия")
    expect(reference_occurrences("abc", "abcd") == [], "эталон: шаблон длиннее")
    expect(prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0],
           f"prefix_function('abcabcd') = {prefix_function('abcabcd')}")
    expect(prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3],
           f"prefix_function('aabaaab') = {prefix_function('aabaaab')}")


def check_algorithms_boundary() -> None:
    """Граничные случаи для всех алгоритмов поиска."""
    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        expect(search("aaaa", "aa")[0] == [0, 1, 2], f"{name}: перекрытия")
        expect(search("abc", "abc")[0] == [0], f"{name}: шаблон = текст")
        expect(search("abc", "abcd")[0] == [], f"{name}: шаблон длиннее")
        expect(search("", "a")[0] == [], f"{name}: пустой текст")
        expect(search("abc", "")[0] == [], f"{name}: пустой шаблон")


def check_against_reference() -> None:
    """Сверка с эталоном на случайных строках над малым алфавитом:
    короткий алфавит провоцирует и перекрытия, и коллизии хешей."""
    rng = random.Random(0)
    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            expect(occ == expected,
                   f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                   f"получено {occ}, ожидалось {expected}")
            expect(comparisons >= 0, f"{search.__name__}: отрицательный счётчик сравнений")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (("эталон и префикс-функция", check_boundary_and_prefix),
              ("граничные случаи алгоритмов", check_algorithms_boundary),
              ("сверка с эталоном", check_against_reference))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001
            import traceback
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc()
            failed += 1
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> dict:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]
    results: dict = {}
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                results.setdefault(text_name, {}).setdefault(name, []).append(
                    (m, comparisons, t))
                print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")

    print("\nНаклоны log-log времени от |P| (для отчёта):")
    for text_name, by_algo in results.items():
        for name, points in by_algo.items():
            print(f"  {text_name:22s} {name:<12} наклон {log_log_slope([(m, t) for m, _, t in points]):.2f}")
    print("Ожидаемо: на малом алфавите наивный и КМП близки по сравнениям, "
          "Бойер–Мур выигрывает на большом алфавите (естественный текст).")
    return results


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log n, log t)."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


# ---------------------------------------------------------------------------
# 4. Графики
# ---------------------------------------------------------------------------


def plot_results(results: dict, out_dir: Path) -> None:
    """4 панели: сравнения/время × два типа текста, по длине шаблона."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены "
              "(pip install -r requirements.txt)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for col, (text_name, by_algo) in enumerate(results.items()):
        ax_cmp = axes[0][col]
        ax_time = axes[1][col]
        for name, points in by_algo.items():
            ms = [m for m, _, _ in points]
            ax_cmp.plot(ms, [c for _, c, _ in points], marker="o", label=name)
            ax_time.plot(ms, [t for _, _, t in points], marker="o", label=name)
        ax_cmp.set_xscale("log")
        ax_cmp.set_yscale("log")
        ax_cmp.set_xlabel("длина шаблона |P|")
        ax_cmp.set_ylabel("сравнений символов")
        ax_cmp.set_title(f"{text_name}: сравнения")
        ax_cmp.grid(True, which="both", linewidth=0.3)
        ax_cmp.legend()
        ax_time.set_xscale("log")
        ax_time.set_yscale("log")
        ax_time.set_xlabel("длина шаблона |P|")
        ax_time.set_ylabel("время, с")
        ax_time.set_title(f"{text_name}: время")
        ax_time.grid(True, which="both", linewidth=0.3)
        ax_time.legend()
    fig.tight_layout()
    out_path = out_dir / "lab07_search.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён: {out_path}")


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
    results = run_benchmarks(seed)
    plot_results(results, args.out)


if __name__ == "__main__":
    main()