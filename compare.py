"""
compare.py — сравнение алгоритмов Apriori, ECLAT и FP-growth.

Запускает все три алгоритма на одних данных, измеряет:
  - время выполнения (секунды)
  - пиковое потребление памяти (МБ)
  - количество найденных частых наборов
  - количество сгенерированных правил
  - совпадение результатов между алгоритмами

Выводит таблицу сравнения и строит 4 графика:
  1. Столбчатая диаграмма: время / память / наборы / правила
  2. Граф топ-20 ассоциативных правил (Apriori)
  3. Гистограммы распределения метрик
  4. Тепловая карта корреляций метрик

Запуск: python compare.py
"""

import time
import tracemalloc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from data_loader import (
    load_movielens_transactions,
    generate_rules,
    print_top_rules,
    save_rules_csv,
    MIN_SUPPORT,
    MIN_CONFIDENCE,
)
from apriori   import apriori
from eclat     import eclat
from fpgrowth  import run_fpgrowth, run_fpgrowth_with_sets, fpgrowth_rules_to_dicts


# ─────────────────────────────────────────────────────────────────────────────
# Замер времени и памяти
# ─────────────────────────────────────────────────────────────────────────────

def measure(func, *args):
    """
    Запускает func(*args), возвращает (result, elapsed_sec, peak_mem_mb).
    """
    tracemalloc.start()
    t0     = time.time()
    result = func(*args)
    elapsed = time.time() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 1024 / 1024


# ─────────────────────────────────────────────────────────────────────────────
# Визуализация
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(stats):
    """
    Столбчатые диаграммы: время, память, наборы, правила.
    stats = {'Apriori': {'time':..,'mem':..,'sets':..,'rules':..}, ...}
    """
    algs   = list(stats.keys())
    colors = ['#5DADE2', '#58D68D', '#F5CBA7']

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fields = [
        ('time',  'Время работы (с)',            '{:.2f}'),
        ('mem',   'Память пиковая (МБ)',          '{:.1f}'),
        ('sets',  'Частых наборов',               '{:d}'),
        ('rules', 'Сгенерировано правил',         '{:d}'),
    ]
    for ax, (field, title, fmt) in zip(axes, fields):
        vals = [stats[a][field] for a in algs]
        bars = ax.bar(algs, vals, color=colors[:len(algs)], edgecolor='black', linewidth=0.5)
        ax.set_title(title, fontsize=11)
        for bar, val in zip(bars, vals):
            label = fmt.format(val)
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    label, ha='center', va='bottom', fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)

    plt.suptitle('Сравнение алгоритмов поиска ассоциативных правил', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('compare_algorithms.png', dpi=100)
    plt.show()
    print("[+] Сохранено: compare_algorithms.png")


def plot_rules_graph(rules, top_n=20):
    """Граф топ правил по SC."""
    if not rules:
        return
    top = sorted(rules, key=lambda x: x['SC'], reverse=True)[:top_n]
    G   = nx.DiGraph()
    for r in top:
        a = ', '.join(sorted(r['A'])[:2]) + ('...' if len(r['A']) > 2 else '')
        b = ', '.join(sorted(r['B'])[:2]) + ('...' if len(r['B']) > 2 else '')
        G.add_edge(a, b, weight=r['SC'])

    plt.figure(figsize=(14, 9))
    pos     = nx.spring_layout(G, seed=42, k=2.5)
    weights = [G[u][v]['weight'] * 20 for u, v in G.edges()]
    nx.draw(G, pos, with_labels=True,
            node_color='#AED6F1', node_size=3000,
            font_size=7, arrows=True, arrowstyle='->',
            arrowsize=15, width=weights, edge_color='#5D6D7E')
    plt.title("Топ-20 ассоциативных правил (Apriori)", fontsize=13)
    plt.tight_layout()
    plt.savefig('graph_rules.png', dpi=100)
    plt.show()
    print("[+] Сохранено: graph_rules.png")


def plot_metrics_histograms(rules):
    """Гистограммы метрик."""
    if not rules:
        return
    df      = pd.DataFrame(rules).replace([float('inf'), -float('inf')], np.nan)
    metrics = ['Support', 'Confidence', 'Lift', 'Leverage', 'Conviction', 'SC']
    colors  = ['#5DADE2', '#58D68D', '#F5CBA7', '#BB8FCE', '#F1948A', '#76D7C4']

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, m, c in zip(axes.flatten(), metrics, colors):
        col = df[m].dropna()
        if len(col) == 0:
            continue
        ax.hist(col, bins=25, color=c, edgecolor='black', alpha=0.85)
        ax.axvline(col.mean(), color='red', linestyle='--', linewidth=1.2,
                   label=f'Mean={col.mean():.3f}')
        ax.set_title(f'Распределение {m}', fontsize=11)
        ax.set_xlabel(m)
        ax.set_ylabel('Частота')
        ax.legend(fontsize=8)

    plt.suptitle('Метрики ассоциативных правил (Apriori)', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('metrics_histograms.png', dpi=100)
    plt.show()
    print("[+] Сохранено: metrics_histograms.png")


def plot_heatmap(rules):
    """Тепловая карта корреляций метрик."""
    if not rules:
        return
    metrics  = ['Support', 'Confidence', 'Lift', 'Leverage', 'Conviction', 'SC']
    df       = pd.DataFrame(rules)[metrics].replace([float('inf'), -float('inf')], np.nan).dropna()
    if df.empty:
        return
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    im      = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, interpolation='none')
    plt.colorbar(im, ax=ax, label='Коэффициент корреляции')
    ax.set_xticks(range(len(metrics)))
    ax.set_yticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=40, ha='right')
    ax.set_yticklabels(metrics)
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                    color='white' if abs(v) > 0.6 else 'black', fontsize=9)
    ax.set_title('Корреляция метрик ассоциативных правил', fontsize=12)
    plt.tight_layout()
    plt.savefig('heatmap_corr.png', dpi=100)
    plt.show()
    print("[+] Сохранено: heatmap_corr.png")


# ─────────────────────────────────────────────────────────────────────────────
# Основной блок
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEP = "=" * 75
    print(SEP)
    print("СРАВНЕНИЕ АЛГОРИТМОВ: Apriori vs ECLAT vs FP-growth (MovieLens 100k)")
    print(SEP)

    transactions = load_movielens_transactions()
    if not transactions:
        exit(1)

    n_trans = len(transactions)
    print(f"\nПараметры: min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}\n")

    stats = {}

    # ── Apriori ───────────────────────────────────────────────────────────────
    print(f"{'─'*60}")
    print("[1/3] APRIORI")
    freq_ap, t_ap, m_ap = measure(apriori, transactions, MIN_SUPPORT)
    rules_ap             = generate_rules(freq_ap, n_trans, MIN_CONFIDENCE)
    stats['Apriori']     = {'time': t_ap, 'mem': m_ap,
                            'sets': len(freq_ap), 'rules': len(rules_ap)}
    print(f"      Время: {t_ap:.2f}с | Память: {m_ap:.1f} МБ | "
          f"Наборов: {len(freq_ap)} | Правил: {len(rules_ap)}")

    # ── ECLAT ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("[2/3] ECLAT")
    freq_ec, t_ec, m_ec = measure(eclat, transactions, MIN_SUPPORT)
    rules_ec             = generate_rules(freq_ec, n_trans, MIN_CONFIDENCE)
    stats['ECLAT']       = {'time': t_ec, 'mem': m_ec,
                            'sets': len(freq_ec), 'rules': len(rules_ec)}
    print(f"      Время: {t_ec:.2f}с | Память: {m_ec:.1f} МБ | "
          f"Наборов: {len(freq_ec)} | Правил: {len(rules_ec)}")

    # ── FP-growth ─────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("[3/3] FP-GROWTH")
    tracemalloc.start()
    rules_fp_df, t_fp, n_freq_fp = run_fpgrowth_with_sets(transactions, MIN_SUPPORT, MIN_CONFIDENCE)
    _, peak_fp        = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    m_fp = peak_fp / 1024 / 1024
    if rules_fp_df is not None:
        rules_fp = fpgrowth_rules_to_dicts(rules_fp_df)
        stats['FP-growth'] = {'time': t_fp, 'mem': m_fp,
                              'sets': n_freq_fp, 'rules': len(rules_fp)}
        print(f"      Время: {t_fp:.2f}с | Память: {m_fp:.1f} МБ | "
              f"Наборов: {n_freq_fp} | Правил: {len(rules_fp)}")
    else:
        rules_fp = []
        print("      FP-growth пропущен (установите mlxtend)")

    # ── Сводная таблица ───────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ:")
    print(f"\n{'Алгоритм':<12} {'Время (с)':>10} {'Память (МБ)':>13} "
          f"{'Наборов':>10} {'Правил':>8}")
    print("-" * 57)
    for alg, s in stats.items():
        sets_s = str(s['sets']) if s['sets'] > 0 else 'N/A'
        print(f"{alg:<12} {s['time']:>10.3f} {s['mem']:>13.1f} "
              f"{sets_s:>10} {s['rules']:>8}")

    # Выводы
    if len(stats) >= 2:
        fastest = min(stats, key=lambda x: stats[x]['time'])
        lowest_mem = min(stats, key=lambda x: stats[x]['mem'])
        print(f"""
Выводы:
  • Самый быстрый: {fastest} ({stats[fastest]['time']:.2f}с)
  • Наименьший расход памяти: {lowest_mem} ({stats[lowest_mem]['mem']:.1f} МБ)
  • Apriori:    прост и наглядно демонстрирует антимонотонность,
                но много проходов по транзакциям.
  • ECLAT:      вертикальное TID-представление, пересечение вместо сканирования,
                быстрее на разреженных данных, больше памяти под TID-списки.
  • FP-growth:  строит компактное дерево, 2 прохода по данным, нет кандидатов,
                лучший выбор для плотных данных и промышленных задач.
""")

    # ── Проверка совпадения результатов Apriori vs ECLAT ─────────────────────
    common = sum(1 for k in freq_ap if k in freq_ec and freq_ap[k] == freq_ec[k])
    print(f"  Совпадение Apriori vs ECLAT: {common}/{len(freq_ap)} наборов "
          f"({100*common/max(len(freq_ap),1):.1f}%)")

    # ── Топ-правила ───────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    if rules_ap:
        print_top_rules(rules_ap, top_n=15, title="ТОП-15 ПРАВИЛ (Apriori, по SC):")
        save_rules_csv(rules_ap, 'rules_apriori.csv')

    # ── Визуализация ──────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("ВИЗУАЛИЗАЦИЯ:")
    plot_comparison(stats)
    plot_rules_graph(rules_ap, top_n=20)
    plot_metrics_histograms(rules_ap)
    plot_heatmap(rules_ap)

    print(f"\n{SEP}")
    print("Сравнение завершено. Все графики сохранены.")
    print(SEP)