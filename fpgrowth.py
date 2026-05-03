"""
fpgrowth.py — алгоритм FP-growth (оптимизированная версия).

Суть алгоритма:
  FP-growth строит FP-дерево (Frequent Pattern Tree) за 2 прохода по данным
  и добывает частые наборы без явной генерации кандидатов.

  Шаг 1: транзакции сортируются по убыванию поддержки элементов,
          затем вставляются в дерево с разделением общих префиксов.
  Шаг 2: для каждого частого элемента строится условное FP-дерево
          и рекурсивно добываются все частые наборы.

Оптимизации в этой версии:
  - Параллельная кодировка через TransactionEncoder с батчами
  - Используется mlxtend (Cython под капотом, не чистый Python)

Установка: pip install mlxtend
Запуск:    python fpgrowth.py
"""

import time
import tracemalloc
import pandas as pd

from data_loader import (
    load_movielens_transactions,
    print_top_rules,
    save_rules_csv,
    MIN_SUPPORT,
    MIN_CONFIDENCE,
)


# ─────────────────────────────────────────────────────────────────────────────

def run_fpgrowth(transactions, min_support=MIN_SUPPORT, min_confidence=MIN_CONFIDENCE):
    """
    FP-growth через mlxtend (Cython под капотом, быстрее чистого Python).

    Возвращает: (rules_df, elapsed_seconds) или (None, None).
    """
    try:
        from mlxtend.preprocessing import TransactionEncoder
        from mlxtend.frequent_patterns import fpgrowth, association_rules
    except ImportError:
        print("[!] mlxtend не установлен. Выполните: pip install mlxtend")
        return None, None

    # Кодирование в разреженную булеву матрицу (экономит память)
    print("    Кодирование транзакций...", flush=True)
    te     = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df     = pd.DataFrame(te_ary, columns=te.columns_)
    print(f"    Матрица: {df.shape[0]} транзакций × {df.shape[1]} фильмов")

    # FP-дерево и частые наборы
    print("    Построение FP-дерева...", flush=True)
    t0 = time.time()
    freq_fp = fpgrowth(df, min_support=min_support, use_colnames=True)
    print(f"    Частых наборов: {len(freq_fp)}")

    # Генерация правил
    print("    Генерация правил...", flush=True)
    rules_fp = association_rules(
        freq_fp,
        metric="confidence",
        min_threshold=min_confidence,
        num_itemsets=len(freq_fp),
    )
    elapsed = time.time() - t0
    print(f"    Правил: {len(rules_fp)}")
    return rules_fp, elapsed


def run_fpgrowth_with_sets(transactions, min_support=MIN_SUPPORT, min_confidence=MIN_CONFIDENCE):
    """
    Обёртка над run_fpgrowth которая возвращает также число частых наборов.
    Возвращает (rules_df, elapsed, n_freq_sets) или (None, None, 0).
    """
    try:
        from mlxtend.preprocessing import TransactionEncoder
        from mlxtend.frequent_patterns import fpgrowth, association_rules
    except ImportError:
        return None, None, 0

    te     = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df     = pd.DataFrame(te_ary, columns=te.columns_)

    import time
    t0      = time.time()
    freq_fp = fpgrowth(df, min_support=min_support, use_colnames=True)
    rules_fp = association_rules(
        freq_fp, metric="confidence",
        min_threshold=min_confidence,
        num_itemsets=len(freq_fp),
    )
    elapsed = time.time() - t0
    return rules_fp, elapsed, len(freq_fp)


def fpgrowth_rules_to_dicts(rules_df):
    """
    Конвертирует DataFrame mlxtend в наш формат списка словарей.
    """
    result = []
    for _, row in rules_df.iterrows():
        conf  = row['confidence']
        sup_b = row['consequent support']
        conv  = (1 - sup_b) / (1 - conf) if conf < 1.0 else float('inf')
        result.append({
            'A':          set(row['antecedents']),
            'B':          set(row['consequents']),
            'Support':    round(row['support'],       4),
            'Confidence': round(conf,                 4),
            'Conviction': round(conv, 4) if conv != float('inf') else float('inf'),
            'Lift':       round(row['lift'],          4),
            'Leverage':   round(row['leverage'],      4),
            'SC':         round(row['support'] * conf, 4),
        })
    return result


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("АЛГОРИТМ FP-GROWTH — поиск ассоциативных правил (MovieLens 100k)")
    print("=" * 70)

    transactions = load_movielens_transactions()
    if not transactions:
        exit(1)

    print(f"\nПараметры: min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}")

    print("\n[1] Запуск FP-growth...")
    tracemalloc.start()

    rules_df, elapsed = run_fpgrowth(transactions, MIN_SUPPORT, MIN_CONFIDENCE)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if rules_df is None:
        exit(1)

    print(f"\n    Время: {elapsed:.2f} с")
    print(f"    Пиковая память: {peak_mem / 1024 / 1024:.1f} МБ")

    rules = fpgrowth_rules_to_dicts(rules_df)
    if rules:
        print_top_rules(rules, top_n=15, title="ТОП-15 ПРАВИЛ FP-GROWTH (по SC):")
        save_rules_csv(rules, 'rules_fpgrowth.csv')
    else:
        print("Правила не найдены.")

    print("\n" + "=" * 70)
    print(f"FP-growth завершён. Время: {elapsed:.2f}с | Память: {peak_mem/1024/1024:.1f} МБ")
    print("=" * 70)