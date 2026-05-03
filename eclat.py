"""
eclat.py — алгоритм ECLAT для поиска ассоциативных правил.

Суть алгоритма:
  ECLAT (Equivalence CLAss Transformation) использует вертикальное
  представление данных вместо горизонтального (как у Apriori).

  Горизонтальное (Apriori): транзакция → список элементов
    T1: [фильм_A, фильм_B, фильм_C]

  Вертикальное (ECLAT): элемент → список транзакций (TID-list)
    фильм_A: {T1, T3, T7, T12}
    фильм_B: {T1, T2, T5, T7}

  Поддержка пары (A, B) = |TID_A ∩ TID_B| — простое пересечение множеств,
  без единого прохода по транзакциям на каждом шаге.

  Поиск ведётся в глубину (DFS): берём элемент A, пересекаем его TID-список
  с TID-списками всех последующих элементов, получая (k+1)-наборы.

Запуск: python eclat.py
"""

import time
import tracemalloc
from collections import defaultdict

from data_loader import (
    load_movielens_transactions,
    generate_rules,
    print_top_rules,
    save_rules_csv,
    MIN_SUPPORT,
    MIN_CONFIDENCE,
)


# ─────────────────────────────────────────────────────────────────────────────

def eclat(transactions, min_support=MIN_SUPPORT):
    """
    ECLAT: поиск частых наборов через вертикальное представление (TID-списки).

    Аргументы:
        transactions -- список списков элементов (фильмов).
        min_support  -- минимальная относительная поддержка (0..1).

    Возвращает:
        Словарь {frozenset: count} всех частых наборов.
    """
    n = len(transactions)
    min_count = max(1, int(min_support * n))

    # Шаг 1: строим вертикальное представление item -> set of TIDs
    tid_dict = defaultdict(set)
    for tid, trans in enumerate(transactions):
        for item in trans:
            tid_dict[item].add(tid)

    # Оставляем только частые 1-элементные наборы
    freq1 = {item: tids for item, tids in tid_dict.items()
             if len(tids) >= min_count}
    print(f"    Частых 1-элементных наборов: {len(freq1)}")

    all_freq = {frozenset([item]): len(tids) for item, tids in freq1.items()}
    _found = [0]

    # Шаг 2: DFS по всем префиксам
    # Сортируем для детерминированного обхода
    items_sorted = sorted(freq1.keys())

    def dfs(prefix_set, prefix_tids, items_list):
        """
        prefix_set  -- текущий frozenset набора
        prefix_tids -- TID-список текущего набора
        items_list  -- список (item, tids) кандидатов для расширения
        """
        for i, (item, tids) in enumerate(items_list):
            new_tids = prefix_tids & tids
            if len(new_tids) < min_count:
                continue

            new_set = prefix_set | frozenset([item])
            all_freq[new_set] = len(new_tids)
            _found[0] += 1
            if _found[0] % 500 == 0:
                print(f"    ... найдено наборов: {len(all_freq)}", flush=True)

            # Рекурсивно расширяем только элементами правее текущего
            dfs(new_set, new_tids, items_list[i+1:])

    # Запускаем DFS для каждого начального элемента
    print("    Запуск DFS...", flush=True)
    items_with_tids = [(item, freq1[item]) for item in items_sorted]

    for i, (item, tids) in enumerate(items_with_tids):
        dfs(frozenset([item]), tids, items_with_tids[i+1:])

    print(f"    Итого найдено наборов: {len(all_freq)}")
    return all_freq


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("АЛГОРИТМ ECLAT — поиск ассоциативных правил (MovieLens 100k)")
    print("=" * 70)

    transactions = load_movielens_transactions()
    if not transactions:
        exit(1)

    n_trans = len(transactions)
    print(f"\nПараметры: min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}")

    print("\n[1] Поиск частых наборов...")
    tracemalloc.start()
    t0 = time.time()

    freq_itemsets = eclat(transactions, MIN_SUPPORT)

    elapsed = time.time() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n    Всего частых наборов: {len(freq_itemsets)}")
    print(f"    Время: {elapsed:.2f} с")
    print(f"    Пиковая память: {peak_mem / 1024 / 1024:.1f} МБ")

    print("\n[2] Генерация правил...")
    rules = generate_rules(freq_itemsets, n_trans, MIN_CONFIDENCE)

    if rules:
        print_top_rules(rules, top_n=15, title="ТОП-15 ПРАВИЛ ECLAT (по SC):")
        save_rules_csv(rules, 'rules_eclat.csv')
    else:
        print("Правила не найдены. Уменьшите MIN_SUPPORT в data_loader.py")

    print("\n" + "=" * 70)
    print(f"ECLAT завершён. Время: {elapsed:.2f}с | Память: {peak_mem/1024/1024:.1f} МБ")
    print("=" * 70)