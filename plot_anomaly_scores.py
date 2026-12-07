#!/usr/bin/env python3
"""
绘制异常分数分布图

从 diagnose_streaming.py 中调用 by-trace 检测方法获取数据

图表布局：3行2列，共6个子图
- 第1行：正常样本、故障2-A
- 第2行：故障2-B、故障2-C
- 第3行：故障2-D、故障2-E
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import tempfile
from fontTools.ttLib import TTCollection
import pickle
import sys
import os
import json
from pathlib import Path

# 添加 diagnose_streaming 到路径
sys.path.insert(0, str(Path(__file__).parent))
from diagnose_streaming import compute_trace_z_scores, BucketManager
import fnmatch

# ── 字体配置 ──
_ttc_path = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
_ttc = TTCollection(_ttc_path)
_tmp = tempfile.NamedTemporaryFile(suffix='.otf', delete=False)
_ttc.fonts[2].save(_tmp.name)
_tmp.close()
fm.fontManager.addfont(_tmp.name)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Noto Serif CJK SC', 'serif']
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.size'] = 11


def trace_contains_root_cause(trace_spans, ground_truth_patterns):
    """
    检查 trace 是否包含根因特征

    Args:
        trace_spans: trace 的 spans 列表
        ground_truth_patterns: 根因特征模式列表

    Returns:
        True 如果 trace 包含任何根因特征，False 否则
    """
    if not ground_truth_patterns:
        return False

    # 特殊处理故障D：检查是否有checkoutservice->shippingservice的span且req中有items
    if any('items.quantity.sum' in p for p in ground_truth_patterns):
        for span in trace_spans:
            um = span.get('um', 'N/A')
            dm = span.get('dm', 'N/A')
            op = span.get('operation', '').split('/')[-1]

            # 检查是否是checkoutservice->shippingservice的span
            if um == 'checkoutservice' and dm == 'shippingservice':
                req = span.get('req', {})
                # 检查req中是否有items字段
                if 'items' in req and isinstance(req['items'], list) and len(req['items']) > 0:
                    return True

            # 检查是否是checkoutservice->emailservice的span
            if um == 'checkoutservice' and dm == 'emailservice':
                req = span.get('req', {})
                # 检查req中是否有order.items字段
                if 'order' in req and isinstance(req['order'], dict):
                    order = req['order']
                    if 'items' in order and isinstance(order['items'], list) and len(order['items']) > 0:
                        return True
        return False

    # 构建 trace 中所有的特征名（包括嵌套字段）
    trace_features = set()

    def extract_nested_keys(obj, prefix=""):
        """递归提取嵌套对象的所有键路径"""
        if isinstance(obj, dict):
            for key, value in obj.items():
                full_key = f"{prefix}.{key}" if prefix else key
                trace_features.add(full_key)
                extract_nested_keys(value, full_key)
        elif isinstance(obj, list) and len(obj) > 0:
            extract_nested_keys(obj[0], prefix)

    for span in trace_spans:
        um = span.get('um', 'N/A')
        dm = span.get('dm', 'N/A')
        op = span.get('operation', '').split('/')[-1]
        span_name = f"{um}->{dm}:{op}"

        # 添加 req 和 resp 特征（包括嵌套字段）
        for req_resp in ['req', 'resp']:
            data = span.get(req_resp, {})
            if isinstance(data, dict):
                extract_nested_keys(data, f"{span_name}.{req_resp}")

    # 检查是否匹配任何根因特征模式
    for pattern in ground_truth_patterns:
        for feature in trace_features:
            if fnmatch.fnmatch(feature, pattern):
                return True

    return False


def load_bucket_traces(bucket_dir='pair_buckets'):
    """
    从预先分好的桶中加载所有trace数据

    Returns:
        dict: {bucket_id: [trace_spans, ...]}
    """
    import os
    from pathlib import Path

    bucket_traces = {}
    bucket_path = Path(bucket_dir)

    for bucket_file in sorted(bucket_path.glob('*.jsonl')):
        bucket_id = bucket_file.stem
        traces = []

        with open(bucket_file, 'r') as f:
            for line in f:
                trace_data = json.loads(line)
                # 每行是一个完整的trace（已经分好的）
                if isinstance(trace_data, list):
                    traces.append(trace_data)
                else:
                    traces.append([trace_data])

        bucket_traces[bucket_id] = traces

    return bucket_traces


def plot_score_distribution(ax, normal_scores, fault_scores, title,
                            p99_threshold=None, show_legend=False, show_ylabel=True):
    """绘制单个子图的分数分布"""
    # 统计0值样本
    normal_zero_count = np.sum(normal_scores == 0)
    fault_zero_count = np.sum(fault_scores == 0) if fault_scores is not None else 0

    # 确定分数范围（过滤掉0值）
    all_scores = np.concatenate([normal_scores, fault_scores]) if fault_scores is not None else normal_scores
    all_scores_nonzero = all_scores[all_scores > 0]

    if len(all_scores_nonzero) == 0:
        return

    min_score = np.min(all_scores_nonzero)
    max_score = np.max(all_scores_nonzero)

    # 使用对数刻度的bins
    bins = np.logspace(np.log10(min_score * 0.9), np.log10(max_score * 1.1), 100)

    # 绘制正常样本分布（只绘制非零值）
    normal_nonzero = normal_scores[normal_scores > 0]
    if len(normal_nonzero) > 0:
        ax.hist(normal_nonzero, bins=bins, alpha=0.6,
                color='#3498DB', label='正常样本', edgecolor='none')

    # 绘制故障样本分布（只绘制非零值）
    if fault_scores is not None and len(fault_scores) > 0:
        fault_nonzero = fault_scores[fault_scores > 0]
        if len(fault_nonzero) > 0:
            ax.hist(fault_nonzero, bins=bins, alpha=0.6,
                    color='#E74C3C', label='故障样本', edgecolor='none', hatch='///')

    # 在最左侧绘制0值样本的柱状图
    if normal_zero_count > 0 or fault_zero_count > 0:
        zero_bin_position = min_score * 0.5  # 0值柱的x位置
        bar_width = zero_bin_position * 0.3  # 柱宽

        # 绘制正常样本的0值柱
        if normal_zero_count > 0:
            ax.bar(zero_bin_position, normal_zero_count, width=bar_width,
                   alpha=0.6, color='#3498DB', edgecolor='none')

        # 绘制故障样本的0值柱（与正常样本并列，不叠加）
        if fault_zero_count > 0:
            # 使用相同的x位置和宽度，让hist自动处理重叠
            ax.bar(zero_bin_position, fault_zero_count, width=bar_width,
                   alpha=0.6, color='#E74C3C', edgecolor='none', hatch='///')

    # 绘制P>=99%阈值线（后移一个桶）
    if p99_threshold is not None and p99_threshold > 0:
        # 计算桶宽度（对数刻度）
        bin_width_factor = (max_score / min_score) ** (1.0 / 100)
        adjusted_threshold = p99_threshold * bin_width_factor
        # 隐藏阈值线
        # ax.axvline(adjusted_threshold, color='#27AE60', linestyle='--',
        #            linewidth=1.5, label=f'整体P≥99%阈值', zorder=10)

    # 设置标签
    ax.set_xlabel('Anomaly Score (log scale)', fontsize=15)
    if show_ylabel:
        ax.set_ylabel('Sample Count (log scale)', fontsize=15)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=8)

    # 设置横轴和纵轴对数刻度
    ax.set_xscale('log')
    ax.set_yscale('log')

    # 设置横轴范围（自适应，但确保阈值线和0值柱可见）
    if normal_zero_count > 0 or fault_zero_count > 0:
        zero_bin_position = min_score * 0.5
        xlim_min = zero_bin_position * 0.3  # 确保0值柱可见
    else:
        xlim_min = min_score * 0.8

    xlim_max = max_score * 1.2
    if p99_threshold is not None and p99_threshold > 0:
        bin_width_factor = (max_score / min_score) ** (1.0 / 100)
        adjusted_threshold = p99_threshold * bin_width_factor
        xlim_max = max(xlim_max, adjusted_threshold * 1.5)
    ax.set_xlim(xlim_min, xlim_max)

    # 网格
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)

    # 图例
    if show_legend:
        # 手动创建图例handles，确保所有图例项都是正确的类型
        from matplotlib.lines import Line2D
        handles = [
            mpatches.Patch(color='#3498DB', alpha=0.6, label='Normal Sample'),
            mpatches.Patch(facecolor='#E74C3C', alpha=0.6, hatch='///', edgecolor='black', label='Fault Sample'),
            # Line2D([0], [0], color='#27AE60', linestyle='--', linewidth=1.5, label='整体P≥99%阈值')
        ]
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.25, 1), fontsize=12, framealpha=0.8)

    # 设置刻度字体大小
    ax.tick_params(labelsize=14)


def main():
    print("=" * 80)
    print("绘制异常分数分布图（使用 by-trace 检测）")
    print("=" * 80)

    # 场景名称映射
    scenario_names = {
        "Fault A (货币转换5%偏差)": "Fault-A",
        "Fault B (邮编归零)": "Fault-B",
        "Fault C (运费+$2)": "Fault-C",
        "Fault D (购物车随机丢商品)": "Fault-D",
        "Fault E (总价不含运费)": "Fault-E"
    }

    # 检查是否有缓存的结果
    cache_file = 'anomaly_scores_cache.pkl'
    if os.path.exists(cache_file):
        print("\n从缓存加载结果...")
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
        all_scores = cache_data['all_scores']
        all_labels = cache_data['all_labels']
        all_scenario_labels = cache_data['all_scenario_labels']
        num_normal = cache_data['num_normal']
        fault_scores_dict = cache_data['fault_scores_dict']
        p99_threshold = cache_data['p99_threshold']
        normal_scores = cache_data['normal_scores']
        print(f"  加载了 {len(all_scores)} 个样本")
    else:
        # 加载 PAIR 模型
        print("\n加载 PAIR 模型...")
        model_file = 'pair_models.pkl'
        if not os.path.exists(model_file):
            print(f"错误：找不到模型文件 {model_file}")
            return

        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)

        bucket_manager = BucketManager()
        bucket_manager.bucket_models = model_data['bucket_models']
        bucket_manager.bucket_vocabularies = model_data.get('bucket_vocabularies', {})
        print(f"  加载了 {len(bucket_manager.bucket_models)} 个桶的模型")

        # 加载故障场景定义
        print("\n加载故障场景定义...")
        scenarios_file = 'fault_scenarios.json'
        if not os.path.exists(scenarios_file):
            print(f"错误：找不到场景文件 {scenarios_file}")
            return

        with open(scenarios_file, 'r') as f:
            scenarios = json.load(f)

        # 加载预先分好的桶数据
        print("\n加载预先分好的桶数据...")
        bucket_traces = load_bucket_traces('pair_buckets')
        print(f"  加载了 {len(bucket_traces)} 个桶")

        # 收集所有分数和标签
        all_scores = []
        all_labels = []
        all_scenario_labels = []
        num_normal = 0

        # 处理正常数据（从桶中提取）
        print("\n处理正常数据...")
        for bucket_id, traces in bucket_traces.items():
            for trace_spans in traces:
                score = compute_trace_z_scores(bucket_manager, trace_spans, return_max_only=True)
                all_scores.append(score)
                all_labels.append(0)  # 0 表示正常
                all_scenario_labels.append('Normal')

        num_normal = len([s for s in all_labels if s == 0])
        print(f"  处理了 {num_normal} 个正常样本")

        # 处理故障数据 - 先收集所有数据，后续根据根因特征判定
        fault_samples_by_scenario = {}
        fault_data_by_scenario = {}  # 存储 (score, trace_spans, has_root_cause) 元组

        for scenario in scenarios:
            scenario_name = scenario['name']
            fault_file = scenario['file']
            ground_truth = scenario.get('ground_truth', [])

            if not os.path.exists(fault_file):
                print(f"  警告：找不到 {fault_file}")
                continue

            print(f"\n处理 {scenario_name}...")
            fault_samples_by_scenario[scenario_name] = 0
            fault_data_by_scenario[scenario_name] = []

            # 从故障文件中按trace_id分组读取
            from collections import defaultdict
            fault_traces_dict = defaultdict(list)

            with open(fault_file, 'r') as f:
                for line in f:
                    span_data = json.loads(line)
                    trace_id = span_data.get('trace_id')
                    fault_traces_dict[trace_id].append(span_data)

            # 处理每个trace
            for trace_id, trace_spans in fault_traces_dict.items():
                score = compute_trace_z_scores(bucket_manager, trace_spans, return_max_only=True)
                has_root_cause = trace_contains_root_cause(trace_spans, ground_truth)

                fault_data_by_scenario[scenario_name].append((score, trace_spans, has_root_cause))
                fault_samples_by_scenario[scenario_name] += 1

            print(f"  处理了 {fault_samples_by_scenario[scenario_name]} 个样本")

        # 转换为 numpy 数组
        all_scores = np.array(all_scores)
        all_labels = np.array(all_labels)

        print(f"\n总样本数: {len(all_scores)}")
        print(f"正常样本数: {num_normal}")
        print(f"故障样本数: {len(all_scores) - num_normal}")

        # 提取正常样本分数
        normal_scores = all_scores[all_labels == 0]
        print(f"\n正常样本分数统计:")
        print(f"  min={np.min(normal_scores):.2f}, max={np.max(normal_scores):.2f}, "
              f"median={np.median(normal_scores):.2f}, mean={np.mean(normal_scores):.2f}")

        # 计算P>=99%阈值
        p99_threshold = 19458.44
        print(f"  P>=99%阈值: {p99_threshold:.2f}")

        # 根据根因特征重新标记故障样本
        print(f"\n根据根因特征重新标记故障样本...")
        for scenario_name, fault_data in fault_data_by_scenario.items():
            for score, trace_spans, has_root_cause in fault_data:
                all_scores = np.append(all_scores, score)
                # 只有包含根因特征的样本才标记为故障
                label = 1 if has_root_cause else 0
                all_labels = np.append(all_labels, label)
                all_scenario_labels.append(scenario_name)

        # 按场景提取故障分数
        fault_scores_dict = {}

        for scenario_name in fault_samples_by_scenario.keys():
            scenario_scores = [s for s, l, sc in zip(all_scores, all_labels, all_scenario_labels)
                              if sc == scenario_name and l == 1]
            scenario_scores = np.array(scenario_scores)
            fault_scores_dict[scenario_name] = scenario_scores

            # 计算召回率
            if len(scenario_scores) > 0:
                detected = np.sum(scenario_scores > p99_threshold)
                recall = detected / len(scenario_scores) if len(scenario_scores) > 0 else 0

                short_name = scenario_name.split('(')[0].strip()
                print(f"\n{short_name}:")
                print(f"  样本数: {len(scenario_scores)}")
                print(f"  min={np.min(scenario_scores):.2f}, max={np.max(scenario_scores):.2f}, "
                      f"median={np.median(scenario_scores):.2f}, mean={np.mean(scenario_scores):.2f}")
                print(f"  召回率@P>=99%: {recall:.1%} ({detected}/{len(scenario_scores)})")
            else:
                short_name = scenario_name.split('(')[0].strip()
                print(f"\n{short_name}:")
                print(f"  样本数: 0（未检测到根因特征）")

        # 保存缓存
        print("\n保存缓存...")
        cache_data = {
            'all_scores': all_scores,
            'all_labels': all_labels,
            'all_scenario_labels': all_scenario_labels,
            'num_normal': num_normal,
            'fault_scores_dict': fault_scores_dict,
            'p99_threshold': p99_threshold,
            'normal_scores': normal_scores
        }
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"  缓存已保存到 {cache_file}")

    # 创建图表
    print("\n绘制图表...")
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))

    # 第1行第1列：正常样本
    plot_score_distribution(axes[0, 0], normal_scores, None,
                           'Normal Samples', p99_threshold, show_legend=True, show_ylabel=True)

    # 第1行第2列 ~ 第3行第2列：故障样本
    positions = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    scenario_order = [
        "Fault A (货币转换5%偏差)",
        "Fault B (邮编归零)",
        "Fault C (运费+$2)",
        "Fault D (购物车随机丢商品)",
        "Fault E (总价不含运费)"
    ]

    for i, scenario_name in enumerate(scenario_order):
        row, col = positions[i]
        fault_scores = fault_scores_dict[scenario_name]
        title = scenario_names[scenario_name]
        # 第二列不显示纵轴标签
        show_ylabel = (col == 0)
        # 其他图不显示图例
        if len(fault_scores) > 0:
            plot_score_distribution(axes[row, col], normal_scores, fault_scores,
                                   title, p99_threshold, show_legend=False, show_ylabel=show_ylabel)
        else:
            # 如果没有故障样本，显示空白提示
            axes[row, col].text(0.5, 0.5, '未检测到根因特征',
                               ha='center', va='center', fontsize=15, transform=axes[row, col].transAxes)
            axes[row, col].set_title(title, fontsize=15, fontweight='bold', pad=8)

    # 调整布局
    plt.tight_layout()

    # 保存图表（PDF和PNG）
    output_pdf = 'pair_anomaly_score_distribution.pdf'
    output_png = 'pair_anomaly_score_distribution.png'

    # 保存 PDF
    plt.savefig(output_pdf, dpi=300, bbox_inches='tight')

    # 使用 ImageMagick 将 PDF 转换为 PNG（保证 hatch 正确渲染）
    import subprocess
    try:
        subprocess.run(['convert', '-density', '600', output_pdf, output_png], check=True)
        print(f"\n图表已保存:")
        print(f"  {output_pdf}")
        print(f"  {output_png}")
    except subprocess.CalledProcessError as e:
        print(f"\n警告: PNG 转换失败: {e}")
        print(f"图表已保存:")
        print(f"  {output_pdf}")

    print("\n完成！")


if __name__ == '__main__':
    main()
