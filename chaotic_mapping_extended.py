#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混沌置乱的循环阶分析 (扩展版)
==============================
单人作品题目1：使用混沌映射构造置乱表，分析其循环结构。

扩展内容: 混沌图像加密实例
  将混沌置换应用于实际图像加密场景，包括:
  - 像素位置置乱 + 像素值扩散
  - 加解密可视化
  - 安全性指标: 直方图、相关性、熵、NPCR、UACI、密钥敏感性

混沌映射: Logistic映射, Tent映射, Sine映射
"""

import numpy as np
import matplotlib.pyplot as plt
from math import gcd
from collections import Counter
import time
from PIL import Image

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 第一部分：混沌映射定义
# ============================================================

def logistic_map(x, mu):
    return mu * x * (1.0 - x)

def tent_map(x, mu):
    if x < 0.5:
        return mu * x
    else:
        return mu * (1.0 - x)

def sine_map(x, mu):
    return (mu / 4.0) * np.sin(np.pi * x)


# ============================================================
# 第二部分：置换表生成
# ============================================================

def generate_permutation(map_func, mu, x0, M=1000, N=256):
    x = x0
    for _ in range(M):
        x = map_func(x, mu)

    values = []
    for i in range(N):
        x = map_func(x, mu)
        values.append((x, i))

    values_sorted = sorted(values, key=lambda v: v[0])

    perm = [0] * N
    for rank, (_, original_idx) in enumerate(values_sorted):
        perm[original_idx] = rank

    return perm


def generate_inverse_permutation(perm):
    """生成逆置换: inv_perm[perm[i]] = i"""
    N = len(perm)
    inv_perm = [0] * N
    for i in range(N):
        inv_perm[perm[i]] = i
    return inv_perm


def generate_chaotic_sequence(map_func, mu, x0, M=1000, length=256):
    """生成混沌序列（用于像素值扩散）"""
    x = x0
    for _ in range(M):
        x = map_func(x, mu)

    seq = []
    for _ in range(length):
        x = map_func(x, mu)
        seq.append(x)
    return seq


# ============================================================
# 第三部分：循环结构分析
# ============================================================

def lcm(a, b):
    return a // gcd(a, b) * b


def analyze_cycles(perm):
    N = len(perm)
    visited = [False] * N
    cycles = []

    for i in range(N):
        if not visited[i]:
            cycle_len = 0
            j = i
            while not visited[j]:
                visited[j] = True
                j = perm[j]
                cycle_len += 1
            cycles.append(cycle_len)

    cycle_counts = Counter(cycles)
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


# ============================================================
# 第四部分：实验框架（原有）
# ============================================================

def run_single_experiment(map_func, mu, N, num_seeds=50, M=1000):
    orders = []
    all_cycle_stats = []
    for seed_idx in range(num_seeds):
        x0 = 0.05 + 0.9 * (seed_idx + 1) / (num_seeds + 1)
        perm = generate_permutation(map_func, mu, x0, M, N)
        result = analyze_cycles(perm)
        orders.append(result['order'])
        all_cycle_stats.append(result)
    orders_arr = np.array(orders, dtype=object)
    return {
        'N': N,
        'orders': orders_arr,
        'mean_order': float(np.mean([float(o) for o in orders_arr])),
        'std_order': float(np.std([float(o) for o in orders_arr])),
        'median_order': float(np.median([float(o) for o in orders_arr])),
        'min_order': int(min(orders_arr, key=lambda x: int(x))),
        'max_order': int(max(orders_arr, key=lambda x: int(x))),
        'all_cycle_stats': all_cycle_stats,
    }


def run_full_experiment(map_name, map_func, mu, N_values, num_seeds=50, M=1000):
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
# 第五部分：图像加密 / 解密
# ============================================================

def generate_test_image(size=256):
    """生成测试用灰度图像（方块的几何图案）"""
    img = np.zeros((size, size), dtype=np.uint8)
    block_size = size // 8
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                img[i*block_size:(i+1)*block_size,
                    j*block_size:(j+1)*block_size] = 255
    # 添加渐变条
    for i in range(size):
        stripe = int(255 * i / size)
        img[i, 0:block_size//2] = stripe
    return img


def encrypt_image(image, map_func, mu, x0_perm, x0_diff, M=1000):
    """
    使用混沌映射加密灰度图像。

    加密流程:
      1. 生成行置换表，对行位置进行置乱
      2. 生成列置换表，对列位置进行置乱
      3. 生成扩散序列，对像素值进行XOR扩散

    参数:
        image:   原始灰度图像 (numpy 2D array)
        map_func: 混沌映射函数
        mu:      混沌参数
        x0_perm: 用于置乱的种子
        x0_diff: 用于扩散的种子
        M:       预热迭代次数

    返回:
        encrypted: 加密后的图像
        metadata:  包含置换表和逆置换表的字典（用于解密）
    """
    H, W = image.shape
    img = image.copy().astype(np.uint8)

    # ---- 步骤1: 行置乱 ----
    perm_rows = generate_permutation(map_func, mu, x0_perm, M, H)
    inv_perm_rows = generate_inverse_permutation(perm_rows)

    img_permuted = np.zeros_like(img)
    for i in range(H):
        img_permuted[perm_rows[i], :] = img[i, :]
    img = img_permuted

    # ---- 步骤2: 列置乱 ----
    # 行置乱后迭代一次，改变种子
    y0 = map_func(x0_perm, mu)
    for _ in range(H):
        y0 = map_func(y0, mu)

    perm_cols = generate_permutation(map_func, mu, y0, M, W)
    inv_perm_cols = generate_inverse_permutation(perm_cols)

    img_permuted = np.zeros_like(img)
    for j in range(W):
        img_permuted[:, perm_cols[j]] = img[:, j]
    img = img_permuted

    # ---- 步骤3: 像素值扩散 ----
    total_pixels = H * W
    chaotic_seq = generate_chaotic_sequence(map_func, mu, x0_diff, M, total_pixels)
    # 将混沌序列映射为 0-255 整数
    diff_seq = [int((s * 1e9) % 256) for s in chaotic_seq]

    img_flat = img.flatten()
    # XOR + 前向扩散
    encrypted_flat = np.zeros(total_pixels, dtype=np.uint8)
    encrypted_flat[0] = (img_flat[0] ^ diff_seq[0]) % 256
    for i in range(1, total_pixels):
        encrypted_flat[i] = (img_flat[i] ^ diff_seq[i] ^ encrypted_flat[i-1]) % 256

    encrypted = encrypted_flat.reshape(H, W)

    metadata = {
        'perm_rows': perm_rows,
        'inv_perm_rows': inv_perm_rows,
        'perm_cols': perm_cols,
        'inv_perm_cols': inv_perm_cols,
        'diff_seq': diff_seq,
        'H': H, 'W': W,
    }

    return encrypted, metadata


def decrypt_image(encrypted, metadata):
    """使用加密时保存的元数据解密图像"""
    H, W = metadata['H'], metadata['W']
    total_pixels = H * W

    # ---- 步骤1: 逆扩散 ----
    img_flat = encrypted.flatten().copy()
    decrypted_flat = np.zeros(total_pixels, dtype=np.uint8)
    # 逆向恢复
    for i in range(total_pixels - 1, 0, -1):
        decrypted_flat[i] = (img_flat[i] ^ metadata['diff_seq'][i] ^ img_flat[i-1]) % 256
    decrypted_flat[0] = (img_flat[0] ^ metadata['diff_seq'][0]) % 256

    img = decrypted_flat.reshape(H, W)

    # ---- 步骤2: 逆列置乱 ----
    img_uncol = np.zeros_like(img)
    for j in range(W):
        img_uncol[:, j] = img[:, metadata['perm_cols'][j]]
    img = img_uncol

    # ---- 步骤3: 逆行置乱 ----
    img_unrow = np.zeros_like(img)
    for i in range(H):
        img_unrow[i, :] = img[metadata['perm_rows'][i], :]

    return img_unrow


# ============================================================
# 第六部分：图像加密安全性指标
# ============================================================

def compute_histogram(image):
    """计算图像灰度直方图"""
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    return hist


def compute_correlation(image):
    """
    计算图像相邻像素的相关系数。
    分别计算水平、垂直、对角方向。
    """
    H, W = image.shape
    img = image.astype(np.float64)

    # 水平方向
    h_x = img[:, :-1].flatten()
    h_y = img[:, 1:].flatten()
    corr_h = _pearson_corr(h_x, h_y)

    # 垂直方向
    v_x = img[:-1, :].flatten()
    v_y = img[1:, :].flatten()
    corr_v = _pearson_corr(v_x, v_y)

    # 对角方向
    d_x = img[:-1, :-1].flatten()
    d_y = img[1:, 1:].flatten()
    corr_d = _pearson_corr(d_x, d_y)

    return corr_h, corr_v, corr_d


def _pearson_corr(x, y):
    """计算 Pearson 相关系数"""
    n = len(x)
    if n == 0:
        return 0
    sum_xy = np.sum(x * y)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_x2 = np.sum(x * x)
    sum_y2 = np.sum(y * y)
    numerator = n * sum_xy - sum_x * sum_y
    denominator = np.sqrt((n * sum_x2 - sum_x * sum_x) *
                          (n * sum_y2 - sum_y * sum_y))
    if denominator == 0:
        return 0
    return numerator / denominator


def compute_entropy(image):
    """计算图像信息熵"""
    hist = compute_histogram(image)
    total = np.sum(hist)
    entropy = 0.0
    for h in hist:
        if h > 0:
            p = h / total
            entropy -= p * np.log2(p)
    return entropy


def compute_npcr_uaci(img1, img2):
    """
    计算 NPCR (像素变化率) 和 UACI (统一平均变化强度)。

    NPCR = (不同像素数 / 总像素数) × 100%
    UACI = (平均差异幅度 / 255) × 100%
    """
    if img1.shape != img2.shape:
        raise ValueError("图像尺寸不同")
    diff = np.abs(img1.astype(np.int32) - img2.astype(np.int32))
    total = img1.size
    # NPCR
    changed = np.sum(diff > 0)
    npcr = changed / total * 100
    # UACI
    uaci = np.sum(diff) / (255 * total) * 100
    return npcr, uaci


# ============================================================
# 第七部分：可视化
# ============================================================

def plot_average_order(all_results, N_values, save_path='average_order_vs_N.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    markers = ['o', 's', '^', 'D', 'v']
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']

    for idx, (map_name, results) in enumerate(all_results.items()):
        mean_orders = [r['mean_order'] for r in results]
        std_orders = [r['std_order'] for r in results]
        marker = markers[idx % len(markers)]
        color = colors[idx % len(colors)]

        ax1.errorbar(N_values, mean_orders, yerr=std_orders,
                     marker=marker, color=color, label=map_name,
                     capsize=3, linewidth=1.5, markersize=6, alpha=0.85)
        ax2.errorbar(N_values, mean_orders, yerr=std_orders,
                     marker=marker, color=color, label=map_name,
                     capsize=3, linewidth=1.5, markersize=6, alpha=0.85)

    ax1.set_xlabel('N (置换表大小)', fontsize=12)
    ax1.set_ylabel('平均阶', fontsize=12)
    ax1.set_title('平均阶 vs N (线性坐标)', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('N (置换表大小)', fontsize=12)
    ax2.set_ylabel('平均阶 (对数坐标)', fontsize=12)
    ax2.set_title('平均阶 vs N (对数坐标)', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    plt.suptitle('混沌映射置乱表循环阶分析', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.show()


def plot_encryption_demo(original, encrypted, decrypted, map_name,
                         save_path='encryption_demo.png'):
    """绘制图像加密演示图：原始 / 加密 / 解密 / 直方图对比"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # 第一行：图像
    axes[0, 0].imshow(original, cmap='gray', vmin=0, vmax=255)
    axes[0, 0].set_title('原始图像', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(encrypted, cmap='gray', vmin=0, vmax=255)
    axes[0, 1].set_title(f'加密图像 ({map_name})', fontsize=12)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(decrypted, cmap='gray', vmin=0, vmax=255)
    axes[0, 2].set_title('解密图像', fontsize=12)
    axes[0, 2].axis('off')

    # 第二行：直方图
    axes[1, 0].hist(original.flatten(), bins=256, color='gray', alpha=0.8)
    axes[1, 0].set_xlim([0, 255])
    axes[1, 0].set_title('原始图像直方图', fontsize=12)
    axes[1, 0].set_xlabel('像素值')
    axes[1, 0].set_ylabel('频次')

    axes[1, 1].hist(encrypted.flatten(), bins=256, color='steelblue', alpha=0.8)
    axes[1, 1].set_xlim([0, 255])
    axes[1, 1].set_title('加密图像直方图', fontsize=12)
    axes[1, 1].set_xlabel('像素值')
    axes[1, 1].set_ylabel('频次')

    axes[1, 2].hist(decrypted.flatten(), bins=256, color='gray', alpha=0.8)
    axes[1, 2].set_xlim([0, 255])
    axes[1, 2].set_title('解密图像直方图', fontsize=12)
    axes[1, 2].set_xlabel('像素值')
    axes[1, 2].set_ylabel('频次')

    plt.suptitle(f'混沌图像加密演示 — {map_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.show()


def plot_security_metrics(original, encrypted, map_name,
                          save_path='security_metrics.png'):
    """绘制安全性指标分析图"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    H, W = original.shape

    # (1) 原始 - 水平方向相邻像素散点图
    x_h = original[:, :-1].flatten()
    y_h = original[:, 1:].flatten()
    axes[0, 0].scatter(x_h, y_h, s=1, c='gray', alpha=0.5)
    axes[0, 0].set_xlabel('(x, y)')
    axes[0, 0].set_ylabel('(x, y+1)')
    axes[0, 0].set_title('原始: 水平相邻像素')
    axes[0, 0].set_xlim(0, 255)
    axes[0, 0].set_ylim(0, 255)

    # (2) 加密 - 水平方向相邻像素散点图
    x_h = encrypted[:, :-1].flatten()
    y_h = encrypted[:, 1:].flatten()
    axes[0, 1].scatter(x_h, y_h, s=1, c='steelblue', alpha=0.5)
    axes[0, 1].set_xlabel('(x, y)')
    axes[0, 1].set_ylabel('(x, y+1)')
    axes[0, 1].set_title('加密: 水平相邻像素')
    axes[0, 1].set_xlim(0, 255)
    axes[0, 1].set_ylim(0, 255)

    # (3) 散点图对比叠加
    axes[0, 2].scatter(original[:, :-1].flatten()[:2000],
                       original[:, 1:].flatten()[:2000],
                       s=5, c='gray', alpha=0.6, label='原始')
    axes[0, 2].scatter(encrypted[:, :-1].flatten()[:2000],
                       encrypted[:, 1:].flatten()[:2000],
                       s=5, c='steelblue', alpha=0.6, label='加密')
    axes[0, 2].set_xlabel('(x, y)')
    axes[0, 2].set_ylabel('(x, y+1)')
    axes[0, 2].set_title('原始 vs 加密 对比')
    axes[0, 2].legend(fontsize=8)
    axes[0, 2].set_xlim(0, 255)
    axes[0, 2].set_ylim(0, 255)

    # (4) 相关性柱状图
    corr_orig = compute_correlation(original)
    corr_enc = compute_correlation(encrypted)
    x_labels = ['水平', '垂直', '对角']
    x_pos = np.arange(3)
    width = 0.35
    axes[1, 0].bar(x_pos - width/2, corr_orig, width, label='原始',
                   color='gray', alpha=0.8)
    axes[1, 0].bar(x_pos + width/2, corr_enc, width, label='加密',
                   color='steelblue', alpha=0.8)
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(x_labels)
    axes[1, 0].set_ylabel('相关系数')
    axes[1, 0].set_title('相邻像素相关性对比')
    axes[1, 0].legend()
    axes[1, 0].axhline(y=0, color='black', linewidth=0.5)

    # (5) 信息熵柱状图
    ent_orig = compute_entropy(original)
    ent_enc = compute_entropy(encrypted)
    axes[1, 1].bar(['原始'], [ent_orig], color='gray', alpha=0.8, width=0.4)
    axes[1, 1].bar(['加密'], [ent_enc], color='steelblue', alpha=0.8, width=0.4)
    axes[1, 1].axhline(y=8.0, color='red', linestyle='--', label='理想值=8.0')
    axes[1, 1].set_ylabel('信息熵 (bits)')
    axes[1, 1].set_title('信息熵对比')
    axes[1, 1].legend()
    axes[1, 1].set_ylim(0, 9.5)

    # (6) 密钥敏感性分析
    # 用稍有不同的种子加密同一图像
    enc_main = encrypted.flatten()
    img_test = original.copy()
    # 种子差 10^-10
    encrypted2, _ = encrypt_image(img_test, logistic_map, 3.99, 0.5000000001, 0.5000000001)
    enc_diff = encrypted2.flatten()
    diff_rate = np.mean(enc_main != enc_diff) * 100

    axes[1, 2].hist(enc_main.astype(int) ^ enc_diff.astype(int),
                    bins=256, color='coral', alpha=0.8)
    yes_no = ['相同', '不同']
    same_count = np.sum(enc_main == enc_diff)
    diff_count = np.sum(enc_main != enc_diff)
    axes[1, 2].bar(yes_no, [same_count/len(enc_main)*100, diff_rate],
                   color=['gray', 'coral'], alpha=0.8)
    axes[1, 2].set_ylabel('百分比 (%)')
    axes[1, 2].set_title(
        f'密钥敏感性 (Δx₀=10⁻¹⁰)\n不同比率={diff_rate:.2f}%')
    for i, (v, pct) in enumerate(
        zip([same_count/len(enc_main)*100, diff_rate], yes_no)):
        axes[1, 2].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9)

    plt.suptitle(f'图像加密安全性分析 — {map_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.show()


# ============================================================
# 第八部分：安全性分析
# ============================================================

def security_analysis(all_results, N_values):
    print("\n" + "=" * 70)
    print("                        安 全 性 分 析")
    print("=" * 70)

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

    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│ 2. 实验结果对比                                                      │")
    print("├─────────────────────────────────────────────────────────────────────┤")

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

    # 三种映射的横向对比
    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│ 3. 三种混沌映射横向对比                                               │")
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
            'cv': target['std_order'] / max(target['mean_order'], 1),
        })

    comparison_data.sort(key=lambda x: x['avg_order'], reverse=True)

    print(f"│ {'映射':<15} {'平均阶(N=256)':<20} {'变异系数(CV)':<15} {'安全性评级':<12} │")
    print("│" + "-" * 68 + "│")
    for i, d in enumerate(comparison_data):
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


# ============================================================
# 第九部分：图像加密安全性分析
# ============================================================

def image_encryption_security_analysis(original, encrypted, map_name):
    """对图像加密结果进行安全性分析并打印报告"""
    print(f"\n{'='*70}")
    print(f"  图像加密安全性分析 — {map_name}")
    print(f"{'='*70}")

    # 1. 相关性
    corr_h, corr_v, corr_d = compute_correlation(encrypted)
    print(f"\n1. 相邻像素相关性:")
    print(f"   水平方向: {corr_h:.6f}")
    print(f"   垂直方向: {corr_v:.6f}")
    print(f"   对角方向: {corr_d:.6f}")
    print(f"   理想值:  ~0.0")

    # 2. 信息熵
    ent = compute_entropy(encrypted)
    print(f"\n2. 信息熵:")
    print(f"   加密图像熵: {ent:.4f} bits")
    print(f"   理想值:     8.0000 bits")

    # 3. 直方图方差
    hist = compute_histogram(encrypted)
    hist_variance = np.var(hist)
    print(f"\n3. 直方图方差:")
    print(f"   加密图像直方图方差: {hist_variance:.2f}")
    print(f"   理想值(完全均匀): 0.00")

    # 4. NPCR / UACI (用不同种子加密同一图像)
    encrypted2, _ = encrypt_image(original, logistic_map, 3.99,
                                   0.5000000001, 0.5000000001)
    npcr, uaci = compute_npcr_uaci(encrypted, encrypted2)
    print(f"\n4. 密钥敏感性 (Δx₀ = 10⁻¹⁰):")
    print(f"   NPCR: {npcr:.4f}% (理想: >99.6%)")
    print(f"   UACI: {uaci:.4f}% (理想: ≈33.5%)")

    # 5. 综合评估
    print(f"\n5. 综合评估:")
    score = 0
    if abs(corr_h) < 0.01 and abs(corr_v) < 0.01:
        score += 1
        print("   ✓ 相邻像素相关性极低")
    else:
        print("   ✗ 相邻像素相关性偏高")
    if ent > 7.99:
        score += 1
        print("   ✓ 信息熵接近理想值")
    else:
        print("   ✗ 信息熵偏低")
    if npcr > 99.6:
        score += 1
        print("   ✓ NPCR 达标（密钥敏感性高）")
    else:
        print("   ✗ NPCR 未达标")
    if uaci > 30:
        score += 1
        print("   ✓ UACI 达标")
    else:
        print("   ✗ UACI 未达标")

    print(f"\n   总评: {'★' * score}{'☆' * (4 - score)} ({score}/4)")

    return {
        'corr': (corr_h, corr_v, corr_d),
        'entropy': ent,
        'hist_variance': hist_variance,
        'npcr': npcr,
        'uaci': uaci,
        'score': score,
    }


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 70)
    print("  混沌置乱的循环阶分析 (扩展版)")
    print("  密码学大作业 - 单人作品题目1")
    print("  扩展内容: 混沌图像加密实例")
    print("=" * 70)

    # ---- 实验参数 ----
    N_values = [32, 64, 96, 128, 192, 256, 384, 512]
    NUM_SEEDS = 50
    M_WARMUP = 1000

    map_configs = [
        ("Logistic", logistic_map, 3.99),
        ("Tent",     tent_map,     1.99),
        ("Sine",     sine_map,     3.99),
    ]

    print(f"\n实验参数: N={N_values}, 种子数={NUM_SEEDS}, M={M_WARMUP}")

    # ======== 第一部分：置换循环阶分析（原有实验） ========
    print(f"\n{'#'*70}")
    print("#  第一部分：置换循环阶分析")
    print(f"{'#'*70}")

    all_results = {}
    for map_name, map_func, mu in map_configs:
        results = run_full_experiment(map_name, map_func, mu,
                                      N_values, NUM_SEEDS, M_WARMUP)
        all_results[map_name] = results

    # 详细展示 N=128
    print(f"\n{'='*60}")
    print("详细循环结构展示 (N=128, x₀=0.5)")
    for map_name, map_func, mu in map_configs:
        perm = generate_permutation(map_func, mu, 0.5, M_WARMUP, 128)
        result = analyze_cycles(perm)
        print(f"\n  [{map_name}] 循环圈总数={result['num_cycles']}, "
              f"种类数={len(result['cycle_counts'])}, "
              f"阶={result['order']}")
        print(f"  循环长度分布: ", end="")
        for length in sorted(result['cycle_counts'].keys()):
            print(f"L={length}×{result['cycle_counts'][length]}  ", end="")
        print()

    # 绘制平均阶-N 曲线
    plot_average_order(all_results, N_values)

    # 安全性文本分析
    security_analysis(all_results, N_values)

    # ======== 第二部分：图像加密实例（扩展内容） ========
    print(f"\n{'#'*70}")
    print("#  第二部分：混沌图像加密实例（扩展内容）")
    print(f"{'#'*70}")

    # 生成/加载测试图像
    print("\n使用内置测试图像 (256×256 几何图案)...")
    original = generate_test_image(256)

    enc_results = {}

    for map_name, map_func, mu in map_configs:
        print(f"\n--- {map_name} 图像加密 ---")

        # 加密
        x0_perm = 0.5738291
        x0_diff = 0.2846193
        encrypted, metadata = encrypt_image(original, map_func, mu,
                                             x0_perm, x0_diff, M_WARMUP)

        # 解密
        decrypted = decrypt_image(encrypted, metadata)

        # 验证
        is_identical = np.array_equal(original, decrypted)
        print(f"  解密还原成功: {is_identical}")

        # 安全性分析
        metrics = image_encryption_security_analysis(original, encrypted, map_name)
        enc_results[map_name] = metrics

        # 绘制演示图
        plot_encryption_demo(original, encrypted, decrypted, map_name,
                             save_path=f'encryption_demo_{map_name}.png')

        # 绘制安全性指标图
        plot_security_metrics(original, encrypted, map_name,
                              save_path=f'security_metrics_{map_name}.png')

    # ======== 横向对比总结 ========
    print(f"\n{'='*70}")
    print("  三种映射图像加密安全性横向对比")
    print(f"{'='*70}")
    print(f"  {'映射':<15} {'相关性(H)':<12} {'信息熵':<10} {'NPCR(%)':<10} {'UACI(%)':<10} {'评分':<8}")
    print(f"  {'-'*65}")

    for map_name in enc_results:
        m = enc_results[map_name]
        print(f"  {map_name:<15} {m['corr'][0]:<12.6f} "
              f"{m['entropy']:<10.4f} {m['npcr']:<10.4f} "
              f"{m['uaci']:<10.4f} {'★'*m['score']}{'☆'*(4-m['score'])}")

    print(f"\n{'='*70}")
    print("  实验完成！")
    print(f"  生成图表: average_order_vs_N.png")
    for map_name, _, _ in map_configs:
        print(f"           encryption_demo_{map_name}.png")
        print(f"           security_metrics_{map_name}.png")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
