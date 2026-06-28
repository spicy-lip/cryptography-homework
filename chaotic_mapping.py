#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混沌置乱的循环阶分析
====================
单人作品题目1：使用混沌映射构造置乱表，分析其循环结构（循环圈长度种类、
每种长度的个数、总阶），并对至少3种混沌映射进行测评比较。

混沌映射: Logistic映射, Tent映射, Sine映射
"""

import numpy as np
import matplotlib.pyplot as plt
from math import gcd
from collections import Counter
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 第一部分：混沌映射定义
# ============================================================

def logistic_map(x, mu):
    """
    Logistic 映射: x_{n+1} = μ * x_n * (1 - x_n)
    参数范围: μ ∈ (3.57, 4)，此时呈现混沌特性
    """
    return mu * x * (1.0 - x)


def tent_map(x, mu):
    """
    Tent 映射 (帐篷映射): x_{n+1} = μ * min(x_n, 1 - x_n)
    参数范围: μ ∈ (1, 2]，μ=2时满映射
    """
    if x < 0.5:
        return mu * x
    else:
        return mu * (1.0 - x)


def sine_map(x, mu):
    """
    Sine 映射: x_{n+1} = (μ/4) * sin(π * x_n)
    参数范围: μ ∈ (3.57, 4)，此时呈现混沌特性
    """
    return (mu / 4.0) * np.sin(np.pi * x)


# ============================================================
# 第二部分：置换表生成
# ============================================================

def generate_permutation(map_func, mu, x0, M=1000, N=256):
    """
    使用混沌映射生成置乱表。

    算法步骤:
    1. 用种子 x0 迭代 M 轮（预热，消除初始值影响）
    2. 继续迭代 N 轮，记录每轮的值及其原始序号
    3. 将这 N 个值排序，以每个值在排序后的位置作为置乱索引
       —— 若 x_i 被排在第 j 位，则置乱中将第 i 个数移至第 j 位

    参数:
        map_func: 混沌映射函数
        mu:       混沌参数
        x0:       初始种子
        M:        预热迭代次数（默认1000）
        N:        置换表大小

    返回:
        perm: 长度为 N 的列表，perm[i] = 原位置 i 的元素被移至的新位置
    """
    x = x0

    # 预热迭代 M 轮
    for _ in range(M):
        x = map_func(x, mu)

    # 生成 N 个混沌值，记录 (值, 原始索引)
    values = []
    for i in range(N):
        x = map_func(x, mu)
        values.append((x, i))

    # 按值从小到大排序
    values_sorted = sorted(values, key=lambda v: v[0])

    # 构建置换: perm[原始索引] = 排序后的位置（秩）
    perm = [0] * N
    for rank, (_, original_idx) in enumerate(values_sorted):
        perm[original_idx] = rank

    return perm




# ============================================================
# 第三部分：循环结构分析
# ============================================================

def lcm(a, b):
    """计算两个整数的最小公倍数"""
    return a // gcd(a, b) * b


def analyze_cycles(perm):
    """
    分析置换的循环结构。

    置换可分解为若干不相交的循环圈。从每个未访问元素出发，
    追踪 perm[i] → perm[perm[i]] → ... 直到回到起点，
    即得到一个完整的循环圈。

    参数:
        perm: 置换列表

    返回:
        dict: {
            'cycles':       所有循环长度列表,
            'cycle_counts': Counter({长度: 个数}),
            'num_cycles':   循环圈总数,
            'order':        置换的阶(所有循环长度的LCM),
            'max_cycle':    最长循环长度,
            'min_cycle':    最短循环长度,
        }
    """
    N = len(perm)
    visited = [False] * N
    cycles = []  # 各循环圈的长度

    for i in range(N):
        if not visited[i]:
            # 跟踪一个完整的循环圈
            cycle_len = 0
            j = i
            while not visited[j]:
                visited[j] = True
                j = perm[j]
                cycle_len += 1
            cycles.append(cycle_len)

    # 统计各长度循环圈的数量
    cycle_counts = Counter(cycles)

    # 计算置换的阶 = 所有循环长度的 LCM
    order = 1
    for length in cycles:
        order = lcm(order, length)

    return {
        'cycles': cycles,
        'cycle_counts': cycle_counts,
        'num_cycles': len(cycles),
        'order': order,
        'max_cycle': max(cycles) if cycles else 0,
        'min_cycle': min(cycles) if cycles else 0,
    }


def print_cycle_details(perm, map_name, N):
    """详细打印某个置换表的循环结构"""
    result = analyze_cycles(perm)

    print(f"\n{'='*60}")
    print(f"{map_name} 置乱表循环结构分析 (N={N})")
    print(f"{'='*60}")
    print(f"循环圈总数: {result['num_cycles']}")
    print(f"循环长度种类数: {len(result['cycle_counts'])}")
    print(f"最长循环: {result['max_cycle']}")
    print(f"最短循环: {result['min_cycle']}")
    print(f"置换的阶 (所有循环长度LCM): {result['order']}")
    print(f"\n循环长度分布 (长度: 个数):")
    for length in sorted(result['cycle_counts'].keys()):
        count = result['cycle_counts'][length]
        bar = '█' * min(count, 50)
        print(f"  {length:4d}: {count:3d} 个  {bar}")


# ============================================================
# 第四部分：实验框架
# ============================================================

def run_single_experiment(map_func, mu, N, num_seeds=50, M=1000, seed_gen=None):
    """
    对固定 N 值，使用多个种子运行实验。

    参数:
        map_func:  混沌映射函数
        mu:        混沌参数
        N:         置换表大小
        num_seeds: 种子数量
        M:         预热迭代次数
        seed_gen:  种子生成器函数（可选），若为 None 则均匀采样

    返回:
        dict: 包含所有种子的阶列表、均值、标准差等
    """
    orders = []
    all_cycle_stats = []

    for seed_idx in range(num_seeds):
        # 在 (0.05, 0.95) 范围内生成均匀分布的种子
        if seed_gen:
            x0 = seed_gen(seed_idx, num_seeds)
        else:
            x0 = 0.05 + 0.9 * (seed_idx + 1) / (num_seeds + 1)

        perm = generate_permutation(map_func, mu, x0, M, N)
        result = analyze_cycles(perm)
        orders.append(result['order'])
        all_cycle_stats.append(result)

    orders = np.array(orders, dtype=object)  # 使用 object 以支持大整数

    return {
        'N': N,
        'orders': orders,
        'mean_order': float(np.mean([float(o) for o in orders])),
        'std_order': float(np.std([float(o) for o in orders])),
        'median_order': float(np.median([float(o) for o in orders])),
        'min_order': int(min(orders, key=lambda x: int(x))),
        'max_order': int(max(orders, key=lambda x: int(x))),
        'all_cycle_stats': all_cycle_stats,
    }


def run_full_experiment(map_name, map_func, mu, N_values, num_seeds=50, M=1000):
    """
    对多个 N 值运行完整实验。

    返回:
        list[dict]: 每个 N 值对应的实验结果
    """
    print(f"\n{'='*60}")
    print(f"运行 {map_name} 实验")
    print(f"参数 μ={mu}, M={M}, 种子数={num_seeds}")
    print(f"{'='*60}")

    results = []
    for N in N_values:
        start_t = time.time()
        result = run_single_experiment(map_func, mu, N, num_seeds, M)
        elapsed = time.time() - start_t
        print(f"  N={N:4d} | 平均阶={result['mean_order']:.4e} | "
              f"标准差={result['std_order']:.4e} | 耗时={elapsed:.1f}s")
        results.append(result)

    return results


# ============================================================
# 第五部分：可视化
# ============================================================

def plot_average_order(all_results, N_values, save_path='average_order_vs_N.png'):
    """
    绘制"平均阶 - N"曲线，对比不同混沌映射。
    包含误差棒（±1 标准差）。
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    markers = ['o', 's', '^', 'D', 'v']
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']

    for idx, (map_name, results) in enumerate(all_results.items()):
        mean_orders = [r['mean_order'] for r in results]
        std_orders = [r['std_order'] for r in results]

        marker = markers[idx % len(markers)]
        color = colors[idx % len(colors)]

        # 左图：线性坐标
        ax1.errorbar(N_values, mean_orders, yerr=std_orders,
                     marker=marker, color=color, label=map_name,
                     capsize=3, linewidth=1.5, markersize=6, alpha=0.85)

        # 右图：对数坐标
        ax2.errorbar(N_values, mean_orders, yerr=std_orders,
                     marker=marker, color=color, label=map_name,
                     capsize=3, linewidth=1.5, markersize=6, alpha=0.85)

    # 左图设置
    ax1.set_xlabel('N (置换表大小)', fontsize=12)
    ax1.set_ylabel('平均阶', fontsize=12)
    ax1.set_title('平均阶 vs N (线性坐标)', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 右图设置
    ax2.set_xlabel('N (置换表大小)', fontsize=12)
    ax2.set_ylabel('平均阶 (对数坐标)', fontsize=12)
    ax2.set_title('平均阶 vs N (对数坐标)', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    plt.suptitle('混沌映射置乱表循环阶分析', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n图表已保存至: {save_path}")
    plt.show()


def plot_cycle_distribution_detail(all_results, N_fixed=256, save_path='cycle_distribution.png'):
    """
    绘制固定 N 下的循环长度分布（详细视图）。
    包含：循环长度直方图 + 循环圈数量分布
    """
    n_maps = len(all_results)
    fig, axes = plt.subplots(2, n_maps, figsize=(5 * n_maps, 9))

    if n_maps == 1:
        axes = axes.reshape(2, 1)

    for col, (map_name, results) in enumerate(all_results.items()):
        # 查找 N = N_fixed 的结果
        target = None
        for r in results:
            if r['N'] == N_fixed:
                target = r
                break

        if target is None:
            print(f"警告: 未找到 {map_name} 在 N={N_fixed} 的结果")
            continue

        # ===== 第一行：循环长度直方图 =====
        ax_hist = axes[0, col]
        all_cycles = []
        for stats in target['all_cycle_stats']:
            all_cycles.extend(stats['cycles'])

        ax_hist.hist(all_cycles, bins=40, color='steelblue', edgecolor='white',
                     alpha=0.85, density=False)
        ax_hist.axvline(x=np.mean(all_cycles), color='red', linestyle='--',
                        linewidth=1.5, label=f'均值: {np.mean(all_cycles):.1f}')
        ax_hist.axvline(x=np.median(all_cycles), color='orange', linestyle=':',
                        linewidth=1.5, label=f'中位数: {np.median(all_cycles):.1f}')
        ax_hist.set_xlabel('循环长度', fontsize=10)
        ax_hist.set_ylabel('出现频次', fontsize=10)
        ax_hist.set_title(f'{map_name} - 循环长度分布 (N={N_fixed})', fontsize=11)
        ax_hist.legend(fontsize=8)

        # ===== 第二行：每种子循环圈数量分布 =====
        ax_box = axes[1, col]
        num_cycles_per_seed = [stats['num_cycles']
                               for stats in target['all_cycle_stats']]

        # 理论值：随机置换的期望循环数 = H_N ≈ ln(N) + γ
        gamma = 0.5772156649
        expected_cycles = np.log(N_fixed) + gamma

        ax_box.hist(num_cycles_per_seed, bins=25, color='coral', edgecolor='white',
                    alpha=0.85)
        ax_box.axvline(x=np.mean(num_cycles_per_seed), color='blue',
                       linestyle='--', linewidth=1.5,
                       label=f'均值: {np.mean(num_cycles_per_seed):.1f}')
        ax_box.axvline(x=expected_cycles, color='green', linestyle='-',
                       linewidth=1.5,
                       label=f'随机期望: {expected_cycles:.1f}')
        ax_box.set_xlabel('循环圈数量', fontsize=10)
        ax_box.set_ylabel('频次', fontsize=10)
        ax_box.set_title(f'{map_name} - 循环圈数量分布 (N={N_fixed})', fontsize=11)
        ax_box.legend(fontsize=8)

    plt.suptitle(f'循环结构详细分析 (N={N_fixed})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.show()


def plot_order_log_histogram(all_results, N_fixed=256, save_path='order_histogram.png'):
    """
    绘制固定 N 下各映射的阶的分布直方图（对数坐标）。
    用于观察阶的分散程度。
    """
    fig, axes = plt.subplots(1, len(all_results), figsize=(5 * len(all_results), 4.5))
    if len(all_results) == 1:
        axes = [axes]

    for ax, (map_name, results) in zip(axes, all_results.items()):
        target = None
        for r in results:
            if r['N'] == N_fixed:
                target = r
                break

        if target is None:
            continue

        log_orders = [np.log10(max(float(o), 1)) for o in target['orders']]

        ax.hist(log_orders, bins=25, color='mediumseagreen', edgecolor='white', alpha=0.85)
        ax.axvline(x=np.mean(log_orders), color='red', linestyle='--',
                   label=f'均值: {np.mean(log_orders):.2f} (log10)')
        ax.set_xlabel('log10(阶)', fontsize=10)
        ax.set_ylabel('频次', fontsize=10)
        ax.set_title(f'{map_name} (N={N_fixed})', fontsize=11)
        ax.legend(fontsize=8)

    plt.suptitle(f'置换阶的分布 (N={N_fixed}, 对数坐标)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.show()


# ============================================================
# 第六部分：安全性分析
# ============================================================

def security_analysis(all_results, N_values):
    """
    对混沌映射生成的置乱表进行安全性分析。

    分析维度:
    1. 循环阶与 N 的关系（与随机置换对比）
    2. 循环长度分布均匀性
    3. 不同混沌映射的安全性对比
    4. 短循环对密码学应用的影响
    """
    print("\n" + "=" * 70)
    print("                        安 全 性 分 析")
    print("=" * 70)

    # ---- 理论分析 ----
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│ 1. 理论基础                                                          │
├─────────────────────────────────────────────────────────────────────┤
│ 对于大小为 N 的置换:                                                   │
│ • 所有可能的置换共有 N! 种                                              │
│ • 随机置换的期望循环数: E[C] = H_N ≈ ln(N) + γ (γ ≈ 0.5772)            │
│ • 随机置换中最长循环的期望长度 ≈ 0.624 × N (Golomb-Dickman 常数)         │
│ • 随机置换的阶通常很大，接近 exp(√(N·ln(N)))                             │
│                                                                     │
│ 安全性要求:                                                           │
│ • 置乱表应具有较大的阶（增加暴力破解难度）                                 │
│ • 循环长度应多样化（避免所有循环都很短）                                  │
│ • 不应存在明显规律或可预测的模式                                         │
└─────────────────────────────────────────────────────────────────────┘
""")

    # ---- 实验结果分析 ----
    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│ 2. 实验结果对比                                                      │")
    print("├─────────────────────────────────────────────────────────────────────┤")

    # 表头
    header = f"│ {'映射':<12} {'N':<6} {'平均阶(log10)':<15} {'平均循环数':<12} {'最长循环均值':<13} │"
    print(header)
    print("│" + "-" * 68 + "│")

    gamma = 0.5772156649

    for map_name, results in all_results.items():
        for r in results:
            N = r['N']
            if N in [min(N_values), max(N_values), N_values[len(N_values)//2]]:
                avg_order_log = np.mean([np.log10(max(float(o), 1))
                                         for o in r['orders']])
                avg_num_cycles = np.mean([s['num_cycles']
                                          for s in r['all_cycle_stats']])
                avg_max_cycle = np.mean([s['max_cycle']
                                         for s in r['all_cycle_stats']])

                print(f"│ {map_name:<12} {N:<6} {avg_order_log:<15.2f} "
                      f"{avg_num_cycles:<12.1f} {avg_max_cycle:<13.1f} │")

    print("└" + "-" * 68 + "┘")

    # ---- 与随机置换对比 ----
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│ 3. 与理想随机置换的对比                                                │
├─────────────────────────────────────────────────────────────────────┤
│ 理想随机置换的特征:                                                    │
│ • 置换空间大小为 N!，保证了密钥空间的充分性                               │
│ • 循环数 ≈ ln(N) + 0.577，循环长度呈 Ewens 分布                          │
│ • 混沌映射生成的置乱表仅覆盖了置换空间的一个极小子集                        │
│                                                                     │
│ 混沌置乱的局限:                                                        │
│ • 由连续混沌系统离散化得到，受限于混沌映射的动力学特性                      │
│ • 种子的选择范围有限（理论上实数区间，实际浮点精度有限）                    │
│ • 参数 μ 固定时，不同的种子 x0 只产生确定性序列上的不同偏移                 │
└─────────────────────────────────────────────────────────────────────┘
""")

    # ---- 安全性评估 ----
    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│ 4. 安全性综合评估                                                    │")
    print("├─────────────────────────────────────────────────────────────────────┤")

    # 对每个映射进行 N=256 的分析
    for map_name, results in all_results.items():
        target = None
        for r in results:
            if r['N'] == 256:
                target = r
                break
        if target is None:
            target = results[-1]

        avg_order = target['mean_order']
        avg_cycles = np.mean([s['num_cycles'] for s in target['all_cycle_stats']])
        avg_max_cycle = np.mean([s['max_cycle'] for s in target['all_cycle_stats']])
        all_cycle_lengths = []
        for s in target['all_cycle_stats']:
            all_cycle_lengths.extend(s['cycles'])
        unique_lengths = len(set(all_cycle_lengths))

        N = target['N']
        expected_cycles = np.log(N) + gamma

        print(f"│")
        print(f"│ 【{map_name}】 N={N}:")
        print(f"│   平均阶:          {avg_order:.4e}")
        print(f"│   平均循环数:       {avg_cycles:.1f} (随机期望: {expected_cycles:.1f})")
        print(f"│   平均最长循环:     {avg_max_cycle:.1f} (随机期望: {0.624*N:.1f})")
        print(f"│   循环长度种类数:   {unique_lengths}")
        print(f"│   平均循环长度:     {np.mean(all_cycle_lengths):.1f}")

        # 评估
        if avg_cycles < expected_cycles * 0.5:
            print(f"│   ⚠ 循环数偏少——倾向于形成少量大循环")
        elif avg_cycles > expected_cycles * 1.5:
            print(f"│   ⚠ 循环数偏多——碎片化程度高, 可能存在较多短循环")

        if avg_max_cycle < 0.3 * N:
            print(f"│   ⚠ 最长循环偏短, 整体阶可能偏小")

    print("│")
    print("└─────────────────────────────────────────────────────────────────────┘")

    # ---- 密码学应用建议 ----
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│ 5. 密码学应用建议与风险                                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 风险:                                                               │
│ ① 密钥空间受限:                                                     │
│    混沌映射的参数（μ, x0）虽然是实数，但浮点精度限制了实际密钥空间。       │
│    双精度浮点数约 53 位有效位，密钥空间约 2^106，少于理论值。            │
│                                                                     │
│ ② 短循环问题:                                                       │
│    某些种子可能产生异常短的循环阶（弱密钥）。                            │
│    攻击者可利用这些弱密钥大幅降低破解难度。                              │
│                                                                     │
│ ③ 混沌同步攻击:                                                     │
│    混沌系统对初始条件敏感，但也存在参数估计和同步攻击方法。              │
│                                                                     │
│ ④ 有限精度效应:                                                     │
│    数字计算机上的混沌映射会退化为周期序列（有限状态机）。                │
│    双精度下约 2^53 个可表示值，周期远小于理论连续混沌。                  │
│                                                                     │
│ 建议:                                                               │
│ • 使用多种混沌映射组合，增加复杂度                                      │
│ • 定期更换密钥（μ, x0），限制单一置乱表的使用次数                        │
│ • 考虑使用高精度算术库（如 mpmath）来缓解有限精度退化                    │
│ • 将混沌置乱与其他密码学原语（如S盒、扩散层）结合使用                     │
│ • 对生成的置乱表进行阶的筛查，排除弱密钥                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")

    # ---- 三种映射的横向对比 ----
    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│ 6. 三种混沌映射横向对比                                               │")
    print("├─────────────────────────────────────────────────────────────────────┤")

    comparison_data = []
    for map_name, results in all_results.items():
        target = None
        for r in results:
            if r['N'] == 256:
                target = r
                break
        if target is None:
            target = results[-1]

        comparison_data.append({
            'name': map_name,
            'avg_order': target['mean_order'],
            'std_order': target['std_order'],
            'cv': target['std_order'] / max(target['mean_order'], 1),  # 变异系数
        })

    # 按平均阶排序
    comparison_data.sort(key=lambda x: x['avg_order'], reverse=True)

    print(f"│ {'映射':<15} {'平均阶(N=256)':<20} {'变异系数(CV)':<15} {'安全性评级':<12} │")
    print("│" + "-" * 68 + "│")

    for i, d in enumerate(comparison_data):
        # 评级
        if i == 0:
            rating = "★★★ 较高"
        elif i == 1:
            rating = "★★  中等"
        else:
            rating = "★   一般"

        print(f"│ {d['name']:<15} {d['avg_order']:<20.4e} "
              f"{d['cv']:<15.4f} {rating:<12} │")

    print("└" + "-" * 68 + "┘")
    print()

    return comparison_data


# ============================================================
# 第七部分：主程序
# ============================================================

def main():
    """主函数：运行完整实验流程"""
    print("=" * 60)
    print("  混沌置乱的循环阶分析")
    print("  密码学大作业 - 单人作品题目1")
    print("=" * 60)

    # ---- 实验参数配置 ----
    N_values = [32, 64, 96, 128, 192, 256, 384, 512]
    NUM_SEEDS = 50    # 每种 N 的种子数量
    M_WARMUP = 1000   # 预热迭代次数

    # 混沌映射配置：(名称, 函数, μ参数)
    map_configs = [
        ("Logistic", logistic_map, 3.99),
        ("Tent",     tent_map,     1.99),
        ("Sine",     sine_map,     3.99),
    ]

    print(f"\n实验参数:")
    print(f"  N 值序列: {N_values}")
    print(f"  每种 N 的种子数: {NUM_SEEDS}")
    print(f"  预热迭代次数 M: {M_WARMUP}")
    for name, _, mu in map_configs:
        print(f"  {name} 映射 μ = {mu}")

    # ---- 运行实验 ----
    all_results = {}

    for map_name, map_func, mu in map_configs:
        results = run_full_experiment(map_name, map_func, mu,
                                      N_values, NUM_SEEDS, M_WARMUP)
        all_results[map_name] = results

    # ---- 详细展示：固定 N 下的循环结构 ----
    print(f"\n{'='*60}")
    print("详细循环结构展示 (N=128)")
    print(f"{'='*60}")

    for map_name, map_func, mu in map_configs:
        # 使用中间的种子
        x0_demo = 0.5
        perm = generate_permutation(map_func, mu, x0_demo, M_WARMUP, 128)
        print_cycle_details(perm, map_name, 128)

    # ---- 可视化 ----
    print(f"\n{'='*60}")
    print("生成可视化图表...")
    print(f"{'='*60}")

    # 图1: 平均阶-N 曲线
    plot_average_order(all_results, N_values)

    # 图2: 循环长度分布
    plot_cycle_distribution_detail(all_results, N_fixed=256)

    # 图3: 阶的直方图
    plot_order_log_histogram(all_results, N_fixed=256)

    # ---- 安全性分析 ----
    security_analysis(all_results, N_values)

    print("\n实验完成！共生成 3 张图表。")
    print("  - average_order_vs_N.png   : 平均阶-N 对比曲线")
    print("  - cycle_distribution.png   : 循环长度分布")
    print("  - order_histogram.png      : 阶的分布直方图")


if __name__ == "__main__":
    main()
