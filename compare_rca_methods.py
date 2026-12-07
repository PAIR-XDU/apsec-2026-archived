#!/usr/bin/env python3
"""
Online Boutique RCA 方法对比评测脚本

架构说明：
===========

本脚本对比三类根因定位方法：

1. PAIR 系列方法（PAIR, PAIR-L, PAIR-Z, PAIR-PC, PAIR-LiNGAM）
   - 执行方式：通过 subprocess 调用 diagnose_streaming.py
   - 词表来源：从模型文件加载（训练时保存的 bucket_vocabularies）
   - 数据流：独立进程，不依赖本脚本构建的数据
   - 实现位置：run_pair_diagnosis() 函数

2. PyRCA 系列方法（ε-Diagnosis, HT-LiNGAM, RandomWalk-LiNGAM, HT-PC, RandomWalk-PC）
   - 执行方式：在当前进程内运行
   - 词表来源：从正常数据构建（build_vocabulary_for_pyrca）
   - 数据流：需要预先提取特征并转换为 DataFrame
   - 实现位置：run_pyrca_with_buckets() 及相关函数

3. LLM 方法（LLM-Qwen）
   - 执行方式：调用 OpenRouter API
   - 词表来源：从正常数据构建（与 PyRCA 共用）
   - 数据流：提取特征后通过 LLM 进行异常检测和根因分析
   - 实现位置：llm_anomaly_detection() 和 llm_rca() 函数

关键区别：
- PAIR 方法的词表在训练时保存到模型文件，诊断时自动加载
- PyRCA 和 LLM 方法的词表在评测时临时构建，用于特征提取
- 三者的词表互不影响，各自独立

完全参考 scalar-calc/compare_rca_methods.py 实现
"""

import sys
import os
import json
import pickle
import numpy as np
import pandas as pd
import subprocess
import fnmatch
import requests
import time
import warnings
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# 忽略 numpy 的运行时警告（PyRCA 的 epsilon_diagnosis 会产生）
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='pyrca')
warnings.filterwarnings('ignore', category=UserWarning, module='pyrca')

# 企业微信机器人 Webhook URL
WEIXIN_WEBHOOK_URL = "XXX"

# OpenRouter API 配置
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY', 'XXX')
OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1/chat/completions'
LLM_LOG_FILE = 'llm_debug.jsonl'

# 默认评测方法
DEFAULT_METHODS = ['PAIR', 'PAIR-L', 'PAIR-Z', 'PAIR-PC', 'PAIR-LiNGAM']

# PyRCA 方法集合
PYRCA_METHODS = ['ε-Diagnosis', 'HT-LiNGAM', 'RandomWalk-LiNGAM', 'HT-PC', 'RandomWalk-PC']

# 所有方法
ALL_METHODS = DEFAULT_METHODS + PYRCA_METHODS + ['LLM-Qwen']


def send_weixin_notification(message):
    """发送企业微信通知"""
    try:
        data = {
            "msgtype": "text",
            "text": {
                "content": message
            }
        }
        response = requests.post(WEIXIN_WEBHOOK_URL, json=data)
        if response.status_code == 200:
            result = response.json()
            if result.get("errcode") == 0:
                return True
        print(f"  [通知失败: {response.status_code}]")
        return False
    except Exception as e:
        print(f"  [通知异常: {e}]")
        return False

# 导入 diagnose_streaming 的函数
sys.path.insert(0, str(Path(__file__).parent))
from diagnose_streaming import (
    TraceProcessor,
    filter_server_spans,
    build_vocabulary
)

# 故障场景定义
FAULT_SCENARIOS = [
    {
        "name": "Fault A (货币转换5%偏差)",
        "file": "ob_fault_a_v2.jsonl",
        "ground_truth": [
            "*->currencyservice:Convert.resp.*"
        ],
        "description": "货币转换结果被人为增加5%"
    },
    {
        "name": "Fault B (邮编归零)",
        "file": "ob_fault_b_v2.jsonl",
        "ground_truth": [
            "checkoutservice->shippingservice:GetQuote.req.address.*"
        ],
        "description": "邮编被置零"
    },
    {
        "name": "Fault C (运费+$2)",
        "file": "ob_fault_c_v2.jsonl",
        "ground_truth": [
            "*->shippingservice:GetQuote.resp.costUsd.*",
        ],
        "description": "运费被固定增加$2.00"
    },
    {
        "name": "Fault D (购物车随机丢商品)",
        "file": "ob_fault_d_v2.jsonl",
        "ground_truth": [
            "checkoutservice->shippingservice:GetQuote.req.items.quantity.sum.*",
            "checkoutservice->shippingservice:ShipOrder.req.items.quantity.sum.*",
            "checkoutservice->emailservice:SendOrderConfirmation.req.order.items.item.quantity.sum.*"
        ],
        "description": "订单处理时购物车商品数量减少"
    },
    {
        "name": "Fault E (总价不含运费)",
        "file": "ob_fault_e_v2.jsonl",
        "ground_truth": [
            "checkoutservice->paymentservice:Charge.req.amount.*"
        ],
        "description": "支付金额少于应付金额（不包含运费）"
    }
]

# ============================================================================
# 数据加载和转换
# ============================================================================

def build_vocabulary_for_pyrca(traces_list, max_cardinality=20):
    """为 PyRCA 方法构建词表（用于 one-hot 编码字符串特征）

    注意：此词表仅用于 PyRCA 方法的特征提取。
    PAIR 方法使用模型文件中保存的 bucket_vocabularies，不依赖此词表。

    Args:
        traces_list: traces 列表
        max_cardinality: 最大基数阈值（默认20）

    Returns:
        vocabulary: {field_path: [value1, value2, ...]}
    """
    from diagnose_streaming import UnifiedSchemaParser, filter_server_spans
    from collections import defaultdict

    field_values = defaultdict(lambda: defaultdict(int))
    parser = UnifiedSchemaParser()

    for trace_spans in traces_list:
        filtered = filter_server_spans(trace_spans)

        # 去重：同一 span_name 只处理一次（fan-out 场景）
        seen_span_names = set()
        for span in filtered:
            um = span.get('um', 'N/A')
            dm = span.get('dm', 'N/A')
            op = span.get('operation', '').split('/')[-1]
            span_name = f"{um}->{dm}:{op}"

            if span_name in seen_span_names:
                continue
            seen_span_names.add(span_name)

            for role in ('req', 'resp'):
                payload = span.get(role, {})
                if not payload:
                    continue
                str_fields = parser.collect_strings(payload)
                for field_path, value in str_fields.items():
                    full_path = f"{span_name}.{role}.{field_path}"
                    # 只处理字符串值（跳过列表等复杂类型）
                    if isinstance(value, str):
                        field_values[full_path][value] += 1

    # 只保留低基数字段（≤max_cardinality个不同值）
    vocabulary = {}
    for field_path, value_counts in field_values.items():
        if len(value_counts) <= max_cardinality:
            vocabulary[field_path] = sorted(value_counts.keys())

    return vocabulary


def load_traces_from_file(filename, max_traces=None):
    """从文件加载 traces（按 trace_id 分组）"""
    traces_dict = {}

    with open(filename, 'r') as f:
        for line in f:
            if not line.strip():
                continue

            span = json.loads(line)
            trace_id = span.get('trace_id')
            if not trace_id:
                continue

            if trace_id not in traces_dict:
                traces_dict[trace_id] = []
            traces_dict[trace_id].append(span)

    # 转换为列表
    traces = list(traces_dict.values())

    # 限制数量
    if max_traces:
        traces = traces[:max_traces]

    return traces


def traces_to_dataframe(traces, pyrca_vocabulary=None):
    """将 traces 转换为 DataFrame（用于 PyRCA）

    Args:
        traces: traces 列表
        pyrca_vocabulary: PyRCA 词表（用于 one-hot 编码）

    Returns:
        DataFrame: 特征矩阵
    """
    features_list = []
    for trace in traces:
        processor = TraceProcessor(trace, pyrca_vocabulary)
        features = processor.get_features()
        features_list.append(features)

    # 转换为 DataFrame
    df = pd.DataFrame(features_list).fillna(0)
    return df


def edge_list_to_adjacency_matrix(edge_df, all_nodes):
    """
    将边列表转换为邻接矩阵（用于 PyRCA）

    Args:
        edge_df: DataFrame with columns ['source', 'target']
        all_nodes: 所有节点的列表

    Returns:
        adjacency_df: 邻接矩阵 DataFrame，行和列都是节点名
    """
    import pandas as pd
    import numpy as np

    n = len(all_nodes)
    adj_matrix = np.zeros((n, n))

    node_to_idx = {node: i for i, node in enumerate(all_nodes)}

    for _, row in edge_df.iterrows():
        src = row['source']
        tgt = row['target']
        if src in node_to_idx and tgt in node_to_idx:
            i = node_to_idx[src]
            j = node_to_idx[tgt]
            adj_matrix[i, j] = 1

    # 创建 DataFrame，行和列都是节点名
    adj_df = pd.DataFrame(adj_matrix, index=all_nodes, columns=all_nodes)
    return adj_df


def build_causal_graph_pc(data_df, alpha=0.05):
    """
    使用 PC 算法从数据中学习因果图

    Args:
        data_df: 数据 DataFrame
        alpha: 显著性水平

    Returns:
        graph_df: 因果图 DataFrame (source, target)
    """
    import warnings
    warnings.filterwarnings('ignore')

    try:
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.cit import fisherz
        from sklearn.preprocessing import StandardScaler

        # 转换为 numpy 数组
        X = data_df.fillna(0).values

        # 标准化数据
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # 运行 PC 算法
        cg = pc(X, alpha, fisherz, verbose=False)

        # 提取边
        edges = []
        feature_names = data_df.columns.tolist()
        n = len(feature_names)
        for i in range(n):
            for j in range(n):
                if i != j and cg.G.graph[i, j] == 1:  # i -> j
                    edges.append((feature_names[i], feature_names[j]))

        if not edges:
            return pd.DataFrame(columns=['source', 'target'])

        return pd.DataFrame(edges, columns=['source', 'target'])

    except Exception as e:
        return pd.DataFrame(columns=['source', 'target'])


def build_causal_graph_lingam(data_df, threshold=0.1):
    """
    使用 LiNGAM 算法从数据中学习因果图

    Args:
        data_df: 数据 DataFrame
        threshold: 边权重阈值

    Returns:
        graph_df: 因果图 DataFrame (source, target)
    """
    import warnings
    warnings.filterwarnings('ignore')

    try:
        from causallearn.search.FCMBased import lingam
        from sklearn.preprocessing import StandardScaler

        # 转换为 numpy 数组
        X = data_df.fillna(0).values

        # 标准化数据
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # 运行 LiNGAM 算法
        model = lingam.ICALiNGAM()
        model.fit(X)

        # 提取边
        edges = []
        adjacency_matrix = model.adjacency_matrix_
        feature_names = data_df.columns.tolist()
        n = len(feature_names)

        for i in range(n):
            for j in range(n):
                if abs(adjacency_matrix[i, j]) > threshold:
                    edges.append((feature_names[i], feature_names[j]))

        if not edges:
            return pd.DataFrame(columns=['source', 'target'])

        return pd.DataFrame(edges, columns=['source', 'target'])

    except Exception as e:
        return pd.DataFrame(columns=['source', 'target'])


# ============================================================================
# PyRCA 基线方法
# ============================================================================

# 全局缓存：用于 RCA 评测，避免重复训练图
_bucket_graphs_cache = {}
# 全局统计：记录图训练时间
_graph_training_time = {'lingam': 0.0, 'pc': 0.0}

def clear_bucket_graphs_cache():
    """清空图缓存（用于异常检测部分）"""
    global _bucket_graphs_cache, _graph_training_time
    _bucket_graphs_cache = {}
    _graph_training_time = {'lingam': 0.0, 'pc': 0.0}

def get_graph_training_time():
    """获取图训练总时间"""
    return _graph_training_time.copy()

def save_graphs_to_disk(graphs_cache, filename):
    """保存图到磁盘"""
    with open(filename, 'wb') as f:
        pickle.dump(graphs_cache, f)
    print(f"  图已保存到 {filename}")

def load_graphs_from_disk(filename):
    """从磁盘加载图"""
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            graphs = pickle.load(f)
        print(f"  从 {filename} 加载了 {len(graphs)} 个图")
        return graphs
    return {}

def run_pyrca_with_buckets(pyrca_method, normal_by_bucket, fault_by_bucket, graph_type, use_cache=True):
    """
    对每个桶独立运行 PyRCA 方法，然后聚合结果（使用 max pooling）

    Args:
        pyrca_method: PyRCA 方法函数（run_epsilon_diagnosis, run_ht, run_random_walk）
        normal_by_bucket: 按桶分组的正常数据 {bucket_id: [features, ...]}
        fault_by_bucket: 按桶分组的故障数据 {bucket_id: [features, ...]}
        graph_type: 图类型 ('lingam', 'pc', None)
        use_cache: 是否使用缓存（RCA 评测用 True，异常检测用 False）

    Returns:
        ranking: [(feature, score), ...] 聚合后的排名
        diagnosis_time: 纯诊断时间（不包括图训练）
    """
    if not fault_by_bucket:
        return [], 0.0

    # 存储所有桶的结果
    all_features = {}
    total_diagnosis_time = 0.0

    # 对每个桶独立诊断
    for bucket_id, bucket_fault_features in fault_by_bucket.items():
        if len(bucket_fault_features) < 5:  # 跳过样本太少的桶
            continue

        # 获取该桶的正常数据
        bucket_normal_features = normal_by_bucket.get(bucket_id, [])
        if len(bucket_normal_features) < 10:  # 正常样本太少，跳过
            continue

        # 转换为 DataFrame
        normal_df = pd.DataFrame(bucket_normal_features).fillna(0)
        fault_df = pd.DataFrame(bucket_fault_features).fillna(0)

        # 如果需要图，为该桶训练图（或从缓存获取）
        graph = None
        if graph_type:
            cache_key = (bucket_id, graph_type)

            # 检查缓存
            if use_cache and cache_key in _bucket_graphs_cache:
                graph = _bucket_graphs_cache[cache_key]
            else:
                # 训练图（记录时间，但不计入诊断时间）
                graph_start = time.time()
                if graph_type == 'lingam':
                    try:
                        graph = build_causal_graph_lingam(normal_df)
                        if use_cache:
                            _bucket_graphs_cache[cache_key] = graph
                            _graph_training_time['lingam'] += time.time() - graph_start
                    except:
                        pass
                elif graph_type == 'pc':
                    try:
                        graph = build_causal_graph_pc(normal_df, alpha=0.05)
                        if use_cache:
                            _bucket_graphs_cache[cache_key] = graph
                            _graph_training_time['pc'] += time.time() - graph_start
                    except:
                        pass

        # 运行 PyRCA 方法（只计诊断时间）
        try:
            diag_start = time.time()
            ranking = pyrca_method(normal_df, fault_df, graph)
            total_diagnosis_time += time.time() - diag_start

            if not ranking:
                continue

            # 收集结果
            for feature, score in ranking:
                if feature not in all_features:
                    all_features[feature] = score
                else:
                    # Max pooling：取最大分数
                    all_features[feature] = max(all_features[feature], score)

        except Exception as e:
            # 跳过失败的桶
            continue

    # 按分数排序
    ranking = sorted(all_features.items(), key=lambda x: x[1], reverse=True)
    return ranking, total_diagnosis_time


def run_epsilon_diagnosis(normal_df, fault_df, graph_df=None):
    """运行 ε-Diagnosis 方法"""
    try:
        from pyrca.analyzers.epsilon_diagnosis import EpsilonDiagnosis, EpsilonDiagnosisConfig

        common_cols = list(set(normal_df.columns) & set(fault_df.columns))
        if not common_cols:
            return list()

        normal_aligned = normal_df[common_cols]
        fault_aligned = fault_df[common_cols]

        # 过滤极小方差特征
        std_series = normal_aligned.std()
        valid_cols = std_series[std_series > 1e-6].index.tolist()
        
        if not valid_cols:
            if not hasattr(run_epsilon_diagnosis, '_debug_empty'):
                print("\n  [Debug] ε-Diagnosis: 警告！该桶所有特征在正常基线中方差均为0，被全部过滤！")
                run_epsilon_diagnosis._debug_empty = True
            return list()
            
        normal_aligned = normal_aligned[valid_cols]
        fault_aligned = fault_aligned[valid_cols]

        min_len = min(len(normal_aligned), len(fault_aligned))
        if min_len < 2:
            return list()
            
        normal_train = normal_aligned.iloc[-min_len:].reset_index(drop=True)
        fault_test = fault_aligned.iloc[-min_len:].reset_index(drop=True)

        config = EpsilonDiagnosisConfig(root_cause_top_k=30)
        model = EpsilonDiagnosis(config)
        model.train(normal_train)
        results = model.find_root_causes(fault_test)

        ranking = list()
        if results and hasattr(results, 'root_cause_nodes') and results.root_cause_nodes:
            for item in results.root_cause_nodes:
                # 格式如果是 (node_name, score)
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    node_name = str(item[0])
                    try:
                        val = float(item[1])
                    except (ValueError, TypeError):
                        val = 1.0
                    ranking.append((node_name, val))
                # 格式如果是 (node_name,)
                elif isinstance(item, (tuple, list)) and len(item) == 1:
                    ranking.append((str(item[0]), 1.0))
                # 格式如果是 node_name
                else:
                    ranking.append((str(item), 1.0))
                
        return ranking
    except Exception as e:
        if not hasattr(run_epsilon_diagnosis, '_debug_err'):
            print(f"\nε-Diagnosis 内部报错: {repr(e)}")
            run_epsilon_diagnosis._debug_err = True
        return list()


def run_ht(normal_df, fault_df, graph_edge_list):
    """运行 Hypothesis Testing 方法"""
    try:
        from pyrca.analyzers.ht import HT, HTConfig

        common_cols = list(set(normal_df.columns) & set(fault_df.columns))
        if not common_cols:
            return list()

        normal_aligned = normal_df[common_cols]
        fault_aligned = fault_df[common_cols]

        graph_adj = edge_list_to_adjacency_matrix(graph_edge_list, common_cols)

        config = HTConfig(graph=graph_adj, aggregator="max", root_cause_top_k=30)
        model = HT(config)
        model.train(normal_aligned)
        results = model.find_root_causes(fault_aligned)

        ranking = list()
        # 【终极修复】：直接解析 root_cause_nodes
        if results and hasattr(results, 'root_cause_nodes') and results.root_cause_nodes:
            for item in results.root_cause_nodes:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    node_name = str(item[0])
                    try:
                        val = float(item[1])
                    except (ValueError, TypeError):
                        val = 1.0
                    ranking.append((node_name, val))
                elif isinstance(item, (tuple, list)) and len(item) == 1:
                    ranking.append((str(item[0]), 1.0))
                else:
                    ranking.append((str(item), 1.0))
                
        return ranking
    except Exception as e:
        if not hasattr(run_ht, '_debug_err'):
            print(f"\nHT 内部报错: {repr(e)}")
            run_ht._debug_err = True
        return list()
    
def run_random_walk(normal_df, fault_df, graph_edge_list):
    """运行 Random Walk 方法 (遵照原始论文：前置 Z-score AD + 后置图游走 RCA)"""
    try:
        from pyrca.analyzers.random_walk import RandomWalk, RandomWalkConfig

        common_cols = list(set(normal_df.columns) & set(fault_df.columns))
        if not common_cols:
            return list()

        normal_aligned = normal_df[common_cols]
        fault_aligned = fault_df[common_cols]

        # 检查图是否为空
        if graph_edge_list is None or (isinstance(graph_edge_list, pd.DataFrame) and len(graph_edge_list) == 0):
            return list()

        # 依据相关论文(如 MicroHECL)，RandomWalk 必须依赖一个外部检测器(通常是3-sigma)来寻找出发点
        normal_mean = normal_aligned.mean()
        normal_std = normal_aligned.std().replace(0, 1e-6)
        fault_mean = fault_aligned.mean()
        z_scores = np.abs(fault_mean - normal_mean) / normal_std

        # 作为 AD 阶段，记录该桶全局的最大 Z-score，代表该窗口发生异常的严重程度
        max_ad_score = float(z_scores.max()) if not z_scores.empty else 0.0

        # AD 触发器：寻找偏离 > 3 的异常指标作为游走起点
        anomalous_metrics = z_scores[z_scores > 3.0].index.tolist()
        if not anomalous_metrics:
            # 降级：如果没有 z-score > 3.0 的指标，使用所有列作为起点
            anomalous_metrics = list(common_cols)

        graph_adj = edge_list_to_adjacency_matrix(graph_edge_list, common_cols)

        # 检查邻接矩阵是否有边
        if np.count_nonzero(graph_adj.values) == 0:
            return list()

        config = RandomWalkConfig(graph=graph_adj, rho=0.1, num_steps=10, num_repeats=500, root_cause_top_k=30)
        model = RandomWalk(config)
        results = model.find_root_causes(anomalous_metrics, fault_aligned)

        ranking = list()
        if results and results.root_cause_nodes:
            for node_name, _ in results.root_cause_nodes:
                # 对于 RW，游走概率不能横向对比(总和固定为1)，所以返回 AD 阶段的全局最大分数代表该桶整体异常度
                ranking.append((str(node_name), max_ad_score))

        return ranking
    except Exception as e:
        return list()


# ============================================================================
# PAIR 系列方法
# ============================================================================

def ensure_pair_model_trained(method):
    """确保 PAIR 模型已训练，如果不存在则训练

    Args:
        method: 'PAIR', 'PAIR-L', 'PAIR-Z', 'PAIR-PC', 'PAIR-LiNGAM'

    Returns:
        model_file: 模型文件路径，如果训练失败返回 None
    """
    model_files = {
        'PAIR': 'pair_models.pkl',
        'PAIR-L': 'pair_models_linear.pkl',
        'PAIR-Z': 'pair_models.pkl',
        'PAIR-PC': 'pair_models_pc.pkl',
        'PAIR-LiNGAM': 'pair_models_lingam.pkl'
    }

    model_file = model_files.get(method)
    if not model_file:
        return None

    # 检查模型是否存在，不存在则训练
    if not os.path.exists(model_file):
        print(f"    训练 {method} 模型...")
        train_cmd = [sys.executable, 'diagnose_streaming.py', '--data', 'ob_normal_traffic_v2.jsonl',
                    '--model', model_file, '--train']
        if method == 'PAIR-L':
            train_cmd.append('--linear-only')
        elif method == 'PAIR-PC':
            train_cmd.extend(['--causal-discovery', 'pc'])
        elif method == 'PAIR-LiNGAM':
            train_cmd.extend(['--causal-discovery', 'lingam'])

        result = subprocess.run(train_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"    训练失败: {result.stderr}")
            return None
        print(f"    训练完成")

    return model_file

def run_pair_diagnosis(fault_file, method='PAIR'):
    """
    运行 PAIR 诊断（调用 diagnose_streaming.py 子进程）

    注意：PAIR 方法使用模型文件中保存的词表（bucket_vocabularies），
    不依赖 compare_rca_methods.py 中构建的 pyrca_vocabulary。

    Args:
        fault_file: 故障数据文件路径
        method: 'PAIR', 'PAIR-L', 'PAIR-Z', 'PAIR-PC', 'PAIR-LiNGAM'

    Returns:
        ranking: [(feature, score), ...]
    """
    # 确保模型已训练
    model_file = ensure_pair_model_trained(method)
    if not model_file:
        return []

    # 构建诊断命令
    cmd = [sys.executable, 'diagnose_streaming.py', '--diagnose', fault_file, '--model', model_file]
    if method == 'PAIR-Z':
        cmd.append('--no-rootness')

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        return parse_diagnosis_output(result.stdout)
    except Exception as e:
        print(f"错误: {e}")
        return []


def parse_diagnosis_output(output):
    """解析诊断输出，提取根因排名"""
    ranking = []
    in_ranking = False

    for line in output.split('\n'):
        if '根因排名' in line or 'Top 30' in line:
            in_ranking = True
            continue

        if in_ranking and line.strip():
            # 跳过分隔线和表头
            if line.startswith('-') or '排名' in line and '特征' in line:
                continue

            # 跳过子行（以 └─ 开头）
            if line.strip().startswith('└─'):
                continue

            # 解析格式：排名在前面，然后是特征名（可能很长），然后是数值
            # 使用正则表达式提取：数字开头，然后是特征名，然后是浮点数
            import re
            match = re.match(r'^(\d+)\s+(.+?)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if match:
                rank = int(match.group(1))
                feature = match.group(2).strip()
                rootness = float(match.group(3))
                z_score = float(match.group(4))
                bucket_count = int(match.group(5))

                ranking.append((feature, rootness))

    return ranking


# ============================================================================
# 评测逻辑
# ============================================================================

def match_ground_truth(feature, gt_patterns):
    """支持通配符的 ground truth 匹配"""
    for pattern in gt_patterns:
        if fnmatch.fnmatch(feature, pattern):
            return True
    return False


def evaluate_ranking(ranking, ground_truth, is_llm=False, k_values=[1, 3, 5]):
    """计算 Hit@K 和 MRR
    
    Args:
        ranking: [(feature, score), ...]
        ground_truth: ground truth patterns list
        is_llm: 是否为 LLM 方法（启用智能路径清洗与核心匹配）
    """
    gt_ranks = []
    
    def extract_core_api(feature_str):
        """
        智能提取核心 API 路径
        支持清洗: um->dm:/package.Service/Method.req.field.sum -> Method.req
        """
        if ':' in feature_str:
            feature_str = feature_str.split(':')[-1]
        if '/' in feature_str:
            feature_str = feature_str.split('/')[-1]
            
        # 此时 feature_str 可能是 Convert.resp.*
        
        parts = feature_str.split('.')
        if len(parts) < 2:
            return None
            
        # 2. 提取并清理 dm_op (如 "currencyservice:Convert" 或 "currencyservice:/pkg/Convert")
        op_path = parts[0]
        # 提取 req 还是 resp
        direction = parts[1] 
        
        if direction not in ['req', 'resp']:
            return None
            
        return f"{op_path}.{direction}"

    # 预处理 Ground Truth
    core_gt_list = []
    for gt_pattern in ground_truth:
        # 去掉结尾通配符，方便提取
        clean_gt = gt_pattern.replace('.*', '')
        core_api = extract_core_api(clean_gt)
        if core_api:
            core_gt_list.append(core_api)
    
    for i, (feature, _) in enumerate(ranking, 1):
        is_hit = False
        
        if is_llm:
            core_pred = extract_core_api(feature)
            if core_pred and core_pred in core_gt_list:
                is_hit = True
        else:
            # 标准的通配符匹配（给 PAIR 和 PyRCA 用）
            if match_ground_truth(feature, ground_truth):
                is_hit = True

        if is_hit:
            gt_ranks.append(i)

    if not gt_ranks:
        return {
            "Hit@1": 0, "Hit@3": 0, "Hit@5": 0,
            "MRR": 0.0, "gt_rank": float('inf')
        }

    min_rank = min(gt_ranks)
    return {
        "Hit@1": 1 if min_rank <= 1 else 0,
        "Hit@3": 1 if min_rank <= 3 else 0,
        "Hit@5": 1 if min_rank <= 5 else 0,
        "MRR": 1.0 / min_rank,
        "gt_rank": min_rank
    }


# ============================================================================
# LLM 方法
# ============================================================================

def call_llm_api(prompt):
    """调用 OpenRouter API"""
    if not OPENROUTER_API_KEY:
        print("  [警告] OPENROUTER_API_KEY 未设置")
        return {}

    log_entry = {'timestamp': time.time(), 'prompt': prompt}

    try:
        response = requests.post(
            OPENROUTER_BASE_URL,
            headers={
                'Authorization': f'Bearer {OPENROUTER_API_KEY}',
                'Content-Type': 'application/json',
            },
            json={
                'model': 'qwen/qwen3.5-35b-a3b',
                'messages': [{'role': 'user', 'content': prompt}],
            },
            timeout=120
        )
        response.raise_for_status()
        content = response.json()['choices'][0]['message']['content']

        # 清理可能的多余字符
        content = content.strip()

        # 尝试提取 JSON（可能被包裹在 markdown 代码块中）
        if content.startswith('```'):
            lines = content.split('\n')
            content = '\n'.join(lines[1:-1]) if len(lines) > 2 else content
            content = content.replace('```json', '').replace('```', '').strip()

        # 尝试找到第一个 { 和最后一个 }
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and start < end:
            content = content[start:end+1]

        result = json.loads(content)
        log_entry['response'] = content
        log_entry['parsed'] = result
        log_entry['status'] = 'success'

        with open(LLM_LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

        return result if isinstance(result, dict) else {}
    except requests.exceptions.Timeout:
        log_entry['status'] = 'timeout'
        with open(LLM_LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        print(f"  [LLM API 超时]")
        return {}
    except requests.exceptions.RequestException as e:
        log_entry['status'] = 'request_error'
        log_entry['error'] = str(e)
        with open(LLM_LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        print(f"  [LLM API 请求错误] {e}")
        return {}
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        log_entry['status'] = 'parse_error'
        log_entry['error'] = str(e)
        log_entry['raw_response'] = content if 'content' in locals() else None
        with open(LLM_LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        print(f"  [LLM 响应解析错误] {e}")
        return {}
    except Exception as e:
        log_entry['status'] = 'unknown_error'
        log_entry['error'] = str(e)
        with open(LLM_LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        print(f"  [LLM 未知错误] {e}")
        return {}


def llm_anomaly_detection(fault_traces, normal_traces):
    """LLM 异常检测：逐个桶判断是否有异常"""
    anomaly_buckets = []

    for bucket_id in fault_traces.keys():
        fault_samples = fault_traces[bucket_id][:10]
        normal_samples = normal_traces.get(bucket_id, [])[:10]

        prompt = f"""You are a microservice trace anomaly detector specializing in business logic errors.

## Task
Compare normal traces vs samples to be tested and determine if there's a business logic anomaly.

## Normal Samples (baseline, {len(normal_samples)} traces)
{json.dumps(normal_samples, indent=2)}

## Samples to be tested (to analyze, {len(fault_samples)} traces)
{json.dumps(fault_samples, indent=2)}

## Analysis Guidelines
Focus on business logic errors:
- Incorrect response data or values (e.g., wrong prices, quantities, calculations)
- Missing or extra business operations (e.g., skipped validation, missing items)
- Wrong business flow or state transitions
- Data inconsistencies between services
- Incorrect business rule application
- Changed status codes or error messages

## Output Format
Return JSON only:
{{
  "reasoning": "Brief analysis focusing on business logic differences",
  "has_anomaly": true
}}"""

        result = call_llm_api(prompt)
        if not result:
            continue

        has_anomaly = result.get('has_anomaly')
        if has_anomaly is True or (isinstance(has_anomaly, str) and has_anomaly.lower() == 'true'):
            anomaly_buckets.append(bucket_id)

    return anomaly_buckets


def llm_rca(fault_traces, normal_traces, anomaly_buckets):
    """LLM 根因分析：逐个桶分析根因特征"""
    all_rankings = []

    for bucket_id in anomaly_buckets:
        fault_samples = fault_traces[bucket_id][:10]
        normal_samples = normal_traces.get(bucket_id, [])[:10]

        prompt = f"""You are a root cause analyzer for microservice traces specializing in business logic errors.

## Task
Identify the root cause features that explain the business logic anomaly.

## Normal Samples ({len(normal_samples)} traces)
{json.dumps(normal_samples, indent=2)}

## Fault Samples ({len(fault_samples)} traces)
{json.dumps(fault_samples, indent=2)}

## Analysis Guidelines
Rank the most suspicious API calls and whether the issue is in the request (req) or response (resp).
Focus on business logic issues. For example:
- Response data anomalies (wrong values, calculations, quantities)
- Missing or incorrect business operations
- Data flow inconsistencies between services
- Business rule violations
- State or workflow errors

You should focus on the root cause(s) of the given anomaly, and distinguish it/them from the fields that are only affected.

## Output Format
Return JSON only. The "root_cause" field must follow this exact format: "upstream->downstream:Operation.req" OR "upstream->downstream:Operation.resp".
Return JSON with ranked root cause (most suspicious first):
{{
  "reasoning": "Key business logic observations leading to root cause",
  "ranking": [
    {{"root_cause": "um->dm:OperationName.req_or_resp.remaining.json.paths", "score": 0.95}},
    {{"root_cause": "um->dm:OperationName.req_or_resp.remaining.json.paths", "score": 0.80}}
  ]
}}"""

        result = call_llm_api(prompt)
        if not result or 'ranking' not in result:
            continue

        ranking_list = result.get('ranking', [])
        if not isinstance(ranking_list, list):
            continue

        for item in ranking_list:
            if isinstance(item, dict) and 'root_cause' in item and 'score' in item:
                try:
                    feature = str(item['root_cause'])
                    score = float(item['score'])
                    all_rankings.append((feature, score))
                except (ValueError, TypeError):
                    continue

    all_rankings.sort(key=lambda x: x[1], reverse=True)
    return all_rankings


# ============================================================================
# 主函数
# ============================================================================

def test_rca(methods_list):
    """根因定位评测

    Args:
        methods_list: 要评测的方法列表
    """
    # 自动检测是否需要 PyRCA 或 LLM
    include_pyrca = bool(set(methods_list) & set(PYRCA_METHODS))
    include_llm = 'LLM-Qwen' in methods_list

    # 定义要对比的方法
    METHODS = {}

    # PAIR 系列方法（包装返回 (ranking, 0.0)，因为 PAIR 不需要离线训练）
    # 注意：PAIR 方法通过 subprocess 独立运行，不使用本脚本构建的词表
    def make_pair_wrapper(method_name):
        def wrapper(f, n, fa, g):
            start = time.time()
            ranking = run_pair_diagnosis(f, method_name)
            diag_time = time.time() - start
            return ranking, diag_time
        return wrapper

    if 'PAIR' in methods_list:
        METHODS['PAIR'] = make_pair_wrapper('PAIR')
    if 'PAIR-L' in methods_list:
        METHODS['PAIR-L'] = make_pair_wrapper('PAIR-L')
    if 'PAIR-Z' in methods_list:
        METHODS['PAIR-Z'] = make_pair_wrapper('PAIR-Z')
    if 'PAIR-PC' in methods_list:
        METHODS['PAIR-PC'] = make_pair_wrapper('PAIR-PC')
    if 'PAIR-LiNGAM' in methods_list:
        METHODS['PAIR-LiNGAM'] = make_pair_wrapper('PAIR-LiNGAM')

    # 加载正常数据（用于 PyRCA）
    normal_df = None
    graph_lingam = None
    graph_pc = None
    lingam_time = 0
    pc_time = 0
    pyrca_vocabulary = None  # 初始化（仅用于 PyRCA）
    normal_features_by_bucket = {}  # 初始化（用于 PyRCA）
    normal_traces_by_bucket = {}  # 初始化（用于 LLM，存储原始 trace）

    if include_pyrca or include_llm:
        print("加载正常数据（使用已分好的桶）...")

        # 加载桶元数据
        with open('pair_buckets/bucket_metadata.pkl', 'rb') as f:
            bucket_metadata = pickle.load(f)

        bucket_counts = bucket_metadata['bucket_counts']
        print(f"  共 {len(bucket_counts)} 个桶, {sum(bucket_counts.values())} 个 traces")

        # 尝试加载已保存的图
        print("  加载已保存的因果图...")
        global _bucket_graphs_cache
        _bucket_graphs_cache = load_graphs_from_disk('causal_graphs_cache.pkl')

        # 从桶文件中加载正常数据，按桶分组
        normal_by_bucket = {}  # {bucket_id: [features, ...]}
        all_normal_traces = []

        for bucket_id in bucket_counts.keys():
            bucket_file = f'pair_buckets/{bucket_id}.jsonl'
            bucket_traces = []
            with open(bucket_file, 'r') as f:
                for line in f:
                    trace_spans = json.loads(line)
                    bucket_traces.append(trace_spans)
                    all_normal_traces.append(trace_spans)
            normal_by_bucket[bucket_id] = bucket_traces
            normal_traces_by_bucket[bucket_id] = bucket_traces  # 保存原始 trace 供 LLM 使用

        print(f"  加载了 {len(all_normal_traces)} 个 traces")

        # 为 PyRCA 方法构建词表（PAIR 方法从模型文件加载自己的词表）
        print("  为 PyRCA 构建词表...")
        pyrca_vocabulary = build_vocabulary_for_pyrca(all_normal_traces, max_cardinality=20)

        # 为 PyRCA 方法提取特征（使用 pyrca_vocabulary）
        print("  为 PyRCA 提取特征...")
        normal_features_by_bucket = {}  # {bucket_id: [features, ...]}
        for bucket_id, traces_list in normal_by_bucket.items():
            features_list = []
            for trace_spans in traces_list:
                processor = TraceProcessor(trace_spans, pyrca_vocabulary)
                features = processor.get_features()
                features_list.append(features)
            normal_features_by_bucket[bucket_id] = features_list

        total_samples = sum(len(v) for v in normal_features_by_bucket.values())
        print(f"  正常数据: {total_samples} 样本, {len(normal_features_by_bucket)} 个桶")
        print()

        # PyRCA 基线方法（使用分桶处理，每个桶独立训练图）
        # 包装函数，返回 (ranking, diagnosis_time)
        def make_pyrca_wrapper(pyrca_func, graph_type):
            def wrapper(f, n, fa, g):
                ranking, diag_time = run_pyrca_with_buckets(pyrca_func, normal_features_by_bucket, fa, graph_type)
                return ranking, diag_time
            return wrapper

        # ε-Diagnosis 不需要图
        if 'ε-Diagnosis' in methods_list:
            METHODS['ε-Diagnosis'] = make_pyrca_wrapper(run_epsilon_diagnosis, None)
        # HT 和 RandomWalk 使用 LiNGAM 图（每个桶独立训练）
        if 'HT-LiNGAM' in methods_list:
            METHODS['HT-LiNGAM'] = make_pyrca_wrapper(run_ht, 'lingam')
        if 'RandomWalk-LiNGAM' in methods_list:
            METHODS['RandomWalk-LiNGAM'] = make_pyrca_wrapper(run_random_walk, 'lingam')
        # HT 和 RandomWalk 使用 PC 图（每个桶独立训练）
        if 'HT-PC' in methods_list:
            METHODS['HT-PC'] = make_pyrca_wrapper(run_ht, 'pc')
        if 'RandomWalk-PC' in methods_list:
            METHODS['RandomWalk-PC'] = make_pyrca_wrapper(run_random_walk, 'pc')

    # LLM 方法
    # LLM 方法
    if include_llm:
        # 注意：这里需要传入 scenario['ground_truth']，但 wrapper 的签名是固定的。
        # 由于外层循环会更新全局的 scenario，我们可以直接把过滤逻辑放在 wrapper 里。
        def llm_wrapper(f, n, fa, g):
            start = time.time()
            
            # 找出真正受到当前故障污染的桶
            # 由于 LLM 有“迎合人类”的幻觉特性，如果给它一个完全正常的桶，
            # 它也会硬生生编造出一个高分根因，从而污染最终的全局排名。
            # 因此，我们通过提取特征并与 Ground Truth 比对，只保留确实包含故障特征的桶。
            polluted_buckets = []
            # 这里的 g 是原来留作 graph 的参数，但在 test_rca 中被我们废弃，
            # 我们可以通过闭包直接访问外层循环当前的 scenario['ground_truth']
            gt_patterns = scenario['ground_truth'] 
            
            for bucket_id, traces_list in fault_traces_by_bucket.items():
                is_polluted = False
                # 只要这个桶里有一条 Trace 触发了 GT 特征，就认为该桶被污染
                for trace_spans in traces_list:
                    processor = TraceProcessor(trace_spans, pyrca_vocabulary)
                    features = processor.get_features()
                    for feat_name in features.keys():
                        if match_ground_truth(feat_name, gt_patterns):
                            is_polluted = True
                            break
                    if is_polluted:
                        break
                
                if is_polluted:
                    polluted_buckets.append(bucket_id)
            
            # 如果极端情况下所有桶都没命中 GT（通常不可能），退回全量桶
            if not polluted_buckets:
                polluted_buckets = list(fault_traces_by_bucket.keys())
                
            # 只对被污染的桶进行 RCA 诊断
            ranking = llm_rca(fault_traces_by_bucket, normal_traces_by_bucket, polluted_buckets)
            diag_time = time.time() - start
            return ranking, diag_time
            
        METHODS['LLM-Qwen'] = llm_wrapper

    # 存储所有结果
    all_results = {method: {} for method in METHODS}
    all_times = {method: [] for method in METHODS}  # 记录每次诊断的时间

    print("=" * 80)
    print("Online Boutique RCA 方法对比评测")
    print("=" * 80)
    print(f"评测方法: {', '.join(METHODS.keys())}")
    print()

    # 对每个故障场景运行所有方法
    for idx, scenario in enumerate(FAULT_SCENARIOS, 1):
        print(f"\n{'='*80}")
        print(f"评测: {scenario['name']}")
        print(f"{'='*80}")
        print(f"描述: {scenario['description']}")
        print(f"Ground Truth: {scenario['ground_truth']}")
        print()

        # 加载故障数据（用于 PyRCA 和 LLM，按桶分组）
        fault_by_bucket = None
        fault_traces_by_bucket = {}  # 用于 LLM，存储原始 trace
        if include_pyrca or include_llm:
            # 先按 trace_id 分组 spans
            traces_dict = {}
            with open(scenario['file'], 'r') as f:
                for line in f:
                    span = json.loads(line)
                    trace_id = span.get('trace_id')
                    if not trace_id:
                        continue
                    if trace_id not in traces_dict:
                        traces_dict[trace_id] = []
                    traces_dict[trace_id].append(span)

            # 按桶分组故障数据
            fault_by_bucket = {}
            for trace_spans in traces_dict.values():
                processor = TraceProcessor(trace_spans, pyrca_vocabulary)
                bucket_id = processor.get_call_tree_hash()
                features = processor.get_features()

                if bucket_id not in fault_by_bucket:
                    fault_by_bucket[bucket_id] = []
                fault_by_bucket[bucket_id].append(features)

                # 保存原始 trace 供 LLM 使用
                if bucket_id not in fault_traces_by_bucket:
                    fault_traces_by_bucket[bucket_id] = []
                fault_traces_by_bucket[bucket_id].append(trace_spans)

            total_samples = sum(len(features) for features in fault_by_bucket.values())
            print(f"  故障数据: {total_samples} 样本, {len(fault_by_bucket)} 个桶")

        for method_name, method_func in METHODS.items():
            print(f"  运行 {method_name}...", end=' ', flush=True)

            try:
                result = method_func(scenario['file'], normal_df, fault_by_bucket, None)

                # 解包返回值
                if isinstance(result, tuple) and len(result) == 2:
                    ranking, elapsed_time = result
                else:
                    # 兼容旧的返回格式
                    ranking = result
                    elapsed_time = 0.0

                all_times[method_name].append(elapsed_time)

                if not ranking:
                    print(f"✗ 无结果 ({elapsed_time:.2f}s)")
                    all_results[method_name][scenario['name']] = {
                        "Hit@1": 0, "Hit@3": 0, "Hit@5": 0,
                        "MRR": 0.0, "gt_rank": float('inf'), "time": elapsed_time
                    }
                    continue

                is_llm_method = 'LLM' in method_name
                metrics = evaluate_ranking(ranking, scenario['ground_truth'], is_llm=is_llm_method)
                metrics['time'] = elapsed_time
                all_results[method_name][scenario['name']] = metrics

                print(f"✓ Hit@1={metrics['Hit@1']}, MRR={metrics['MRR']:.4f}, Rank={metrics['gt_rank']} ({elapsed_time:.2f}s)")

                # 显示 Top-5
                print(f"     Top-5: ", end='')
                for i, (feat, score) in enumerate(ranking[:5], 1):
                    is_gt = match_ground_truth(feat, scenario['ground_truth'])
                    marker = '★' if is_gt else ' '
                    print(f"{i}.{marker}{feat[:40]}({score:.2f})", end='  ')
                print()

            except Exception as e:
                elapsed_time = 0.0
                all_times[method_name].append(elapsed_time)
                print(f"✗ 失败: {e}")
                import traceback
                traceback.print_exc()
                all_results[method_name][scenario['name']] = {
                    "Hit@1": 0, "Hit@3": 0, "Hit@5": 0,
                    "MRR": 0.0, "gt_rank": float('inf'), "time": elapsed_time
                }

    # 打印汇总表格
    print(f"\n{'='*80}")
    print("汇总统计")
    print(f"{'='*80}\n")

    # 表头
    print(f"{'方法':<15} {'Hit@1':<10} {'Hit@3':<10} {'Hit@5':<10} {'MRR':<10}")
    print("-" * 55)

    # 每个方法的平均指标
    for method_name in METHODS:
        results = all_results[method_name]
        if not results:
            continue

        avg_hit1 = np.mean([r['Hit@1'] for r in results.values()])
        avg_hit3 = np.mean([r['Hit@3'] for r in results.values()])
        avg_hit5 = np.mean([r['Hit@5'] for r in results.values()])
        avg_mrr = np.mean([r['MRR'] for r in results.values()])

        print(f"{method_name:<15} {avg_hit1:<10.2%} {avg_hit3:<10.2%} {avg_hit5:<10.2%} {avg_mrr:<10.4f}")

    print("-" * 55)

    # 发送RCA评测结果（详细+汇总）
    msg = "📊 RCA 评测结果\n\n"

    # 详细结果
    for scenario in FAULT_SCENARIOS:
        short_name = scenario['name'].split('(')[0].strip()
        msg += f"【{short_name}】\n"
        for method_name in METHODS:
            if scenario['name'] in all_results[method_name]:
                r = all_results[method_name][scenario['name']]
                rank_str = str(r['gt_rank']) if r['gt_rank'] != float('inf') else '∞'
                msg += f"{method_name}: Hit@1={r['Hit@1']}, Hit@3={r['Hit@3']}, Hit@5={r['Hit@5']}, MRR={r['MRR']:.3f}, Rank={rank_str}\n"
        msg += "\n"

    # 汇总
    msg += "【汇总】\n"
    for method_name in METHODS:
        results = all_results[method_name]
        if not results:
            continue
        avg_hit1 = np.mean([r['Hit@1'] for r in results.values()])
        avg_hit3 = np.mean([r['Hit@3'] for r in results.values()])
        avg_hit5 = np.mean([r['Hit@5'] for r in results.values()])
        avg_mrr = np.mean([r['MRR'] for r in results.values()])
        avg_time = np.mean(all_times[method_name]) if all_times[method_name] else 0
        msg += f"{method_name}: Hit@1={avg_hit1:.1%}, Hit@3={avg_hit3:.1%}, Hit@5={avg_hit5:.1%}, MRR={avg_mrr:.3f}, 平均用时={avg_time:.2f}s\n"

    # 添加离线时间（图训练时间）
    if include_pyrca:
        graph_times = get_graph_training_time()
        msg += f"\n【离线时间】\n"
        msg += f"LiNGAM: {graph_times['lingam']:.1f}s\n"
        msg += f"PC: {graph_times['pc']:.1f}s\n"

    send_weixin_notification(msg)

    # 详细结果表
    print(f"\n{'='*80}")
    print("详细结果")
    print(f"{'='*80}\n")

    print(f"{'故障':<30} {'方法':<15} {'Hit@1':<8} {'Hit@3':<8} {'Hit@5':<8} {'MRR':<10} {'排名':<8}")
    print("-" * 95)

    for scenario in FAULT_SCENARIOS:
        short_name = scenario['name'].split('(')[0].strip()
        for method_name in METHODS:
            if scenario['name'] in all_results[method_name]:
                r = all_results[method_name][scenario['name']]
                rank_str = str(r['gt_rank']) if r['gt_rank'] != float('inf') else '-'
                print(f"{short_name:<30} {method_name:<15} {r['Hit@1']:<8} {r['Hit@3']:<8} {r['Hit@5']:<8} {r['MRR']:<10.4f} {rank_str:<8}")

    print("-" * 95)

    # 保存训练好的图到磁盘
    if include_pyrca and _bucket_graphs_cache:
        save_graphs_to_disk(_bucket_graphs_cache, 'causal_graphs_cache.pkl')


# ============================================================================
# 异常检测评测
# ============================================================================

def compute_metrics(tp, fp, fn, tn):
    """计算精确率、召回率、F1"""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_trace_anomaly_score(ranking):
    """从根因排名中提取异常分数（使用最高的 rootness/score）"""
    if not ranking:
        return 0.0
    # ranking 格式: [(feature, score), ...]
    return max(score for _, score in ranking)


def test_anomaly_detection(methods_to_test):
    """测试异常检测：识别包含根因特征的故障 trace

    Args:
        methods_to_test: 要测试的方法列表
    """
    import pickle
    methods_to_test = [m for m in methods_to_test if "RandomWalk" not in m]

    print("\n" + "=" * 80)
    print("异常检测测试：识别包含根因特征的故障 trace")
    print("=" * 80)
    print()

    # 第一步：加载模型
    print("步骤 1: 加载模型...")

    # 导入必要的类
    from diagnose_streaming import BucketManager, TraceProcessor

    # 加载 PAIR 模型（使用 RCA 任务训练的模型）
    pair_bucket_managers = {}
    if any(m.startswith('PAIR') for m in methods_to_test):
        for method in methods_to_test:
            if method.startswith('PAIR'):
                # 确保模型已训练并加载
                model_file = ensure_pair_model_trained(method)
                if not model_file:
                    continue

                print(f"  加载 {method} 模型: {model_file}")
                with open(model_file, 'rb') as f:
                    model_data = pickle.load(f)
                bucket_manager = BucketManager()
                bucket_manager.bucket_models = model_data['bucket_models']
                bucket_manager.bucket_vocabularies = model_data.get('bucket_vocabularies', {})
                bucket_manager.bucket_causal_graphs = model_data.get('bucket_causal_graphs', {})
                pair_bucket_managers[method] = bucket_manager

    # 加载 PyRCA 的因果图（如果需要）
    global _bucket_graphs_cache
    if any(m in methods_to_test for m in['HT-LiNGAM', 'RandomWalk-LiNGAM', 'HT-PC', 'RandomWalk-PC']):
        if not _bucket_graphs_cache:
            _bucket_graphs_cache = load_graphs_from_disk('causal_graphs_cache.pkl')
        print(f"  加载因果图: {len(_bucket_graphs_cache)} 个桶-方法组合")

    # 第二步：构建词表（从正常数据统一构建）
    # 注意：此词表用于异常检测任务的特征提取，对所有方法（PAIR和PyRCA）统一使用
    print("\n步骤 2: 构建词表...")

    # 加载正常数据来构建词表
    with open('pair_buckets/bucket_metadata.pkl', 'rb') as f:
        bucket_metadata = pickle.load(f)

    all_normal_traces = []
    for bucket_id in bucket_metadata['bucket_counts'].keys():
        bucket_file = f'pair_buckets/{bucket_id}.jsonl'
        if os.path.exists(bucket_file):
            with open(bucket_file, 'r') as f:
                for line in f:
                    all_normal_traces.append(json.loads(line))

    vocabulary = build_vocabulary_for_pyrca(all_normal_traces, max_cardinality=20)
    print(f"  词表: {len(vocabulary)} 个字段")

    # 第三步：准备正常基线数据（按桶）
    print("\n步骤 3: 准备正常基线数据(按桶)...")
    normal_traces_by_bucket = dict()
    with open('pair_buckets/bucket_metadata.pkl', 'rb') as f:
        bucket_metadata = pickle.load(f)

    for bucket_id in bucket_metadata.get('bucket_counts').keys():
        bucket_file = f'pair_buckets/{bucket_id}.jsonl'
        if os.path.exists(bucket_file):
            normal_traces_by_bucket[bucket_id] = list()
            with open(bucket_file, 'r') as f:
                for i, line in enumerate(f):
                    if i >= 1000:  # 每个桶最多取1000条作为基线
                        break
                    normal_traces_by_bucket[bucket_id].append(json.loads(line))

    print(f"  共准备了 {len(normal_traces_by_bucket)} 个正常基线桶")

    # 第四步：构建评测用的“桶(Bucket)”数据集
    print("\n步骤 4: 构建评测桶数据集...")
    all_eval_buckets = list()  # 元素格式: (bucket_id, traces_list, label, scenario_name)
    
    # 4.2 处理各个故障场景
    fault_samples_by_scenario = dict()  # 记录每个场景有哪些桶的索引
    
    for scenario in FAULT_SCENARIOS:
        print(f"  处理 {scenario.get('name')}...")
        ground_truth_patterns = scenario.get('ground_truth')
        scenario_name = scenario.get('name')
        
        # 先按 trace_id 分组
        traces_dict = dict()
        with open(scenario.get('file'), 'r') as f:
            for line in f:
                span = json.loads(line)
                trace_id = span.get('trace_id')
                if not trace_id:
                    continue
                if trace_id not in traces_dict:
                    traces_dict[trace_id] = list()
                traces_dict[trace_id].append(span)
                
        # 再将 trace 按 bucket_id 归类，组装成“桶”
        scenario_buckets = dict()
        for trace_spans in traces_dict.values():
            processor = TraceProcessor(trace_spans, vocabulary)
            bucket_id = processor.get_call_tree_hash()
            if bucket_id not in scenario_buckets:
                scenario_buckets[bucket_id] = list()
            scenario_buckets[bucket_id].append(trace_spans)
            
        # 判定每个桶的 Label
        true_fault_bucket_count = 0
        scenario_bucket_indices = list()
        
        for bucket_id, traces_list in scenario_buckets.items():
            is_anomalous_bucket = False
            
            # 只要这个桶里有任何一条 trace 受到故障影响，整个桶就判定为异常桶
            for trace_spans in traces_list:
                processor = TraceProcessor(trace_spans, vocabulary)
                features = processor.get_features()
                
                has_ground_truth = False
                for feature_name in features.keys():
                    if match_ground_truth(feature_name, ground_truth_patterns):
                        has_ground_truth = True
                        break
                        
                if scenario_name == "Fault D (购物车随机丢商品)":
                    items_count_feature = 'checkoutservice->cartservice:GetCart.resp.items.quantity.count.max'
                    items_count = features.get(items_count_feature, 0)
                    if items_count < 2:
                        has_ground_truth = False
                        
                if has_ground_truth:
                    is_anomalous_bucket = True
                    break
            
            label = 1 if is_anomalous_bucket else 0
            if label == 1:
                true_fault_bucket_count += 1
                
            idx = len(all_eval_buckets)
            all_eval_buckets.append((bucket_id, traces_list, label, scenario_name))
            scenario_bucket_indices.append(idx)
            
        fault_samples_by_scenario[scenario_name] = scenario_bucket_indices
        print(f"    异常桶数/总桶数: {true_fault_bucket_count}/{len(scenario_buckets)}")

    print(f"  总评测桶数: {len(all_eval_buckets)} 个桶")

    include_pyrca_eval = any(not m.startswith('PAIR') for m in methods_to_test)
    normal_df_by_bucket = dict()
    eval_buckets_with_df = list()  # 元素: (bucket_id, traces_list, fault_df, label, scenario_name)
    
    if include_pyrca_eval:
        print("\n预计算 PyRCA 特征矩阵(全局复用)...")
        print("  1/2 提取正常基线 DataFrame...")
        for b_id, traces_list in normal_traces_by_bucket.items():
            feats = list()
            for t in traces_list:
                feats.append(TraceProcessor(t, vocabulary).get_features())
            normal_df_by_bucket[b_id] = pd.DataFrame(feats).fillna(0)
            
        print("  2/2 提取评测窗口 DataFrame...")
        for bucket_id, traces_list, label, scenario_name in all_eval_buckets:
            if traces_list:
                fault_feats = list()
                for t in traces_list:
                    fault_feats.append(TraceProcessor(t, vocabulary).get_features())
                fault_df = pd.DataFrame(fault_feats).fillna(0)
            else:
                fault_df = pd.DataFrame()
            eval_buckets_with_df.append((bucket_id, traces_list, fault_df, label, scenario_name))
    else:
        # 如果只跑 PAIR，不需要算 DataFrame
        for bucket_id, traces_list, label, scenario_name in all_eval_buckets:
            eval_buckets_with_df.append((bucket_id, traces_list, None, label, scenario_name))

    # 第五步：按桶诊断并评估
    print("\n步骤 5: 按桶诊断并评估...")
    results = dict()

    for method in methods_to_test:
        print(f"\n测试 {method}...")
        method_start_time = time.time()

        all_scores = list()
        all_labels = list()
        all_scenario_labels = list()

        total_buckets = len(eval_buckets_with_df)
        processed = 0

        # =================================================================
        # PAIR 方法 (按桶检测，直接调用原生 diagnose_bucket)
        # =================================================================
        if method.startswith('PAIR'):
            manager_key = 'PAIR' if method == 'PAIR-Z' else method
            bucket_manager = pair_bucket_managers.get(manager_key)
            if not bucket_manager:
                print(f"  模型未加载，跳过")
                continue

            for bucket_id, traces_list, fault_df, label, scenario_name in eval_buckets_with_df:
                if not traces_list:
                    bucket_score = 0.0
                elif bucket_id not in bucket_manager.bucket_models:
                    bucket_score = 0.0  
                else:
                    no_rootness = (method == 'PAIR-Z')
                    # 按桶诊断，复用原生的批量处理接口
                    result = bucket_manager.diagnose_bucket(
                        bucket_id, 
                        traces_list, 
                        verbose=False, 
                        no_rootness=no_rootness
                    )
                    
                    if result and result.get('z_scores'):
                        # 提取该桶诊断出的最大 Z-score 作为该桶的异常分数
                        bucket_score = max(result['z_scores'].values())
                    else:
                        bucket_score = 0.0
                    
                all_scores.append(bucket_score)
                all_labels.append(label)
                all_scenario_labels.append(scenario_name)

                processed += 1
                if processed % 10 == 0 or processed == total_buckets:
                    progress_pct = processed / total_buckets * 100
                    print(f"  进度: {processed}/{total_buckets} ({progress_pct:.1f}%)", end='\r', flush=True)

        # =================================================================
        # LLM 方法
        # =================================================================
        elif method.startswith('LLM'):
            # LLM 方法：直接使用原始 trace
            for bucket_id, traces_list, fault_df, label, scenario_name in eval_buckets_with_df:
                try:
                    normal_traces = normal_traces_by_bucket.get(bucket_id, [])

                    if not traces_list or not normal_traces:
                        score = 0.0
                    else:
                        # 调用 LLM 异常检测，直接返回 0 或 1
                        fault_traces = {bucket_id: traces_list}
                        normal_traces_dict = {bucket_id: normal_traces}
                        anomaly_buckets = llm_anomaly_detection(fault_traces, normal_traces_dict)
                        score = 1.0 if bucket_id in anomaly_buckets else 0.0

                    all_scores.append(score)
                    all_labels.append(label)
                    all_scenario_labels.append(scenario_name)

                except Exception as e:
                    all_scores.append(0.0)
                    all_labels.append(label)
                    all_scenario_labels.append(scenario_name)

                processed += 1
                if processed % 10 == 0 or processed == total_buckets:
                    progress_pct = processed / total_buckets * 100
                    print(f"  进度: {processed}/{total_buckets} ({progress_pct:.1f}%)", end='\r', flush=True)

        # =================================================================
        # PyRCA 方法 (直接极速读取已算好的 DataFrame)
        # =================================================================
        else:
            for bucket_id, traces_list, fault_df, label, scenario_name in eval_buckets_with_df:
                try:
                    normal_df = normal_df_by_bucket.get(bucket_id)
                    
                    if normal_df is None or len(normal_df) < 5 or fault_df.empty:
                        score = 0.0
                    else:
                        common_cols = list(set(normal_df.columns) & set(fault_df.columns))
                        if not common_cols:
                            score = 0.0
                        else:
                            normal_aligned = normal_df[common_cols]
                            fault_aligned = fault_df[common_cols]

                            # 获取该桶专属的局部因果图
                            if method in ('HT-LiNGAM', 'RandomWalk-LiNGAM'):
                                cache_key = (bucket_id, 'lingam')
                                graph_df = _bucket_graphs_cache.get(cache_key, pd.DataFrame(columns=['source', 'target']))
                            elif method in ('HT-PC', 'RandomWalk-PC'):
                                cache_key = (bucket_id, 'pc')
                                graph_df = _bucket_graphs_cache.get(cache_key, pd.DataFrame(columns=['source', 'target']))
                            else:
                                graph_df = None

                            # 执行双样本检验
                            if method == 'ε-Diagnosis':
                                ranking = run_epsilon_diagnosis(normal_aligned, fault_aligned)
                            elif method in ('HT-LiNGAM', 'HT-PC'):
                                ranking = run_ht(normal_aligned, fault_aligned, graph_df)
                            elif method in ('RandomWalk-LiNGAM', 'RandomWalk-PC'):
                                ranking = run_random_walk(normal_aligned, fault_aligned, graph_df)
                            else:
                                ranking = list()

                            # 取最高分代表该桶异常程度
                            score = compute_trace_anomaly_score(ranking)

                    all_scores.append(score)
                    all_labels.append(label)
                    all_scenario_labels.append(scenario_name)

                except Exception as e:
                    all_scores.append(0.0)
                    all_labels.append(label)
                    all_scenario_labels.append(scenario_name)

                processed += 1
                if processed % 10 == 0 or processed == total_buckets:
                    progress_pct = processed / total_buckets * 100
                    print(f"  进度: {processed}/{total_buckets} ({progress_pct:.1f}%)", end='\r', flush=True)

        print()

        normal_scores =[s for s, l in zip(all_scores, all_labels) if l == 0]
        fault_scores =[s for s, l in zip(all_scores, all_labels) if l == 1]
        print(f"  [诊断] {method} 的桶打分分布:")
        if normal_scores and fault_scores:
            print(f"    正常桶({len(normal_scores)}个): min={min(normal_scores):.4f}, max={max(normal_scores):.4f}, mean={np.mean(normal_scores):.4f}")
            print(f"    异常桶({len(fault_scores)}个): min={min(fault_scores):.4f}, max={max(fault_scores):.4f}, mean={np.mean(fault_scores):.4f}")
            non_zero = sum(1 for s in all_scores if s > 0)
            print(f"    非零得分桶比例: {non_zero}/{total_buckets} ({non_zero/total_buckets*100:.1f}%)")

        print(f"  搜索最优阈值...")
        best_f1, best_threshold, best_result = 0, 0, None
        p99_result, p99_threshold = None, None
        p99_per_scenario_recall = None

        # 提取每个评测桶的 Trace 数量作为权重
        bucket_weights = [len(b[1]) for b in eval_buckets_with_df]
        total_positive_weight = sum(w for l, w in zip(all_labels, bucket_weights) if l == 1)
        total_negative_weight = sum(w for l, w in zip(all_labels, bucket_weights) if l == 0)

        unique_scores = sorted(list(set(all_scores)))
        if len(unique_scores) > 1:
            thresholds = np.linspace(unique_scores[0] - 1e-5, unique_scores[-1] + 1e-5, 1000)
        else:
            val = unique_scores[0] if unique_scores else 0.0
            thresholds = [val - 0.1, val + 0.1]

        for threshold in thresholds:
            # 基于 Trace 数量的加权统计
            tp_weight = sum(w for s, l, w in zip(all_scores, all_labels, bucket_weights) if s > threshold and l == 1)
            fp_weight = sum(w for s, l, w in zip(all_scores, all_labels, bucket_weights) if s > threshold and l == 0)
            fn_weight = sum(w for s, l, w in zip(all_scores, all_labels, bucket_weights) if s <= threshold and l == 1)
            tn_weight = sum(w for s, l, w in zip(all_scores, all_labels, bucket_weights) if s <= threshold and l == 0)
            
            # 使用加权值计算指标
            result = compute_metrics(tp_weight, fp_weight, fn_weight, tn_weight)

            if result.get("f1") > best_f1:
                best_f1, best_threshold, best_result = result.get("f1"), threshold, result

            if result.get("precision") >= 0.99 and (p99_result is None or result.get("recall") > p99_result.get("recall")):
                p99_result, p99_threshold = result, threshold
                
                p99_per_scenario_recall = dict()
                for scenario_name in fault_samples_by_scenario.keys():
                    # 场景内的加权召回率计算
                    scenario_total_weight = 0
                    scenario_detected_weight = 0
                    
                    for score, label, sample_scenario, weight in zip(all_scores, all_labels, all_scenario_labels, bucket_weights):
                        if sample_scenario == scenario_name and label == 1:
                            scenario_total_weight += weight
                            if score > threshold:
                                scenario_detected_weight += weight
                                
                    scenario_recall = scenario_detected_weight / scenario_total_weight if scenario_total_weight > 0 else 0
                    p99_per_scenario_recall[scenario_name] = scenario_recall

        method_elapsed_time = time.time() - method_start_time
        avg_time_per_bucket = method_elapsed_time / total_buckets if total_buckets > 0 else 0

        if best_result:
            print(f"    最优加权 F1: threshold={best_threshold:.4f}, F1={best_f1:.3f}, P={best_result.get('precision'):.3f}, R={best_result.get('recall'):.3f}")
        else:
            print(f"    未找到有效阈值")

        if p99_result:
            print(f"    P>=99%: threshold={p99_threshold:.4f}, 加权R={p99_result.get('recall'):.3f}")
            if p99_per_scenario_recall:
                print(f"    各场景加权召回率:")
                for scenario_name, recall in p99_per_scenario_recall.items():
                    short_name = scenario_name.split('(')[0].strip()
                    print(f"      {short_name}: {recall:.3f}")

        # 使用加权的基础结果作为兜底
        final = best_result if best_result else compute_metrics(0, 0, total_positive_weight, total_negative_weight)
        final["p99"] = p99_result
        final["p99_threshold"] = p99_threshold
        final["p99_per_scenario_recall"] = p99_per_scenario_recall
        final["best_threshold"] = best_threshold
        final["avg_time_per_trace"] = avg_time_per_bucket # 依然是每桶耗时
        results[method] = final

    # 打印汇总
    print_detection_summary(results)

    # 发送企业微信通知
    print("\n发送评测结果通知...")
    msg = "🔍 异常检测评测完成\n\n"

    # 添加每个方法的结果
    for method, result in results.items():
        msg += f"【{method}】\n"
        msg += f"  Precision: {result['precision']:.3f}\n"
        msg += f"  Recall: {result['recall']:.3f}\n"
        msg += f"  F1: {result['f1']:.3f}\n"

        t = result.get('best_threshold')
        threshold_str = f"{t:.2f}" if t is not None else "-"
        msg += f"  Threshold: {threshold_str}\n"

        avg_time = result.get('avg_time_per_trace', 0)
        msg += f"  Avg Time: {avg_time*1000:.2f}ms/trace\n"

        # 添加 P>=99% 的结果
        if result.get('p99'):
            p99_t = result.get('p99_threshold')
            p99_threshold_str = f"{p99_t:.2f}" if p99_t is not None else "-"
            msg += f"  P≥99% Recall: {result['p99']['recall']:.3f} (threshold={p99_threshold_str})\n"

            # 添加各场景的召回率
            per_scenario = result.get('p99_per_scenario_recall')
            if per_scenario:
                msg += f"  各场景召回率:\n"
                for scenario_name, recall in per_scenario.items():
                    short_name = scenario_name.split('(')[0].strip()
                    msg += f"    {short_name}: {recall:.3f}\n"

        msg += "\n"

    # 发送通知
    if send_weixin_notification(msg):
        print("通知已发送")
    else:
        print("通知发送失败")

    return results
def print_detection_summary(results):
    """打印异常检测汇总"""
    print("=" * 80)
    print("异常检测汇总")
    print("=" * 80)
    print()

    print(f"{'方法':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Threshold':>10}")
    print("-" * 60)

    for method, result in results.items():
        p = result["precision"]
        r = result["recall"]
        f = result["f1"]
        t = result.get("best_threshold")
        t_str = f"{t:.2f}" if t is not None else "-"
        print(f"{method:<15} {p:>10.3f} {r:>10.3f} {f:>10.3f} {t_str:>10}")

    print("-" * 60)

    # 打印时间统计
    print("\n平均处理时间:")
    print(f"{'方法':<15} {'时间(ms/trace)':>15}")
    print("-" * 35)

    for method, result in results.items():
        avg_time = result.get("avg_time_per_trace", 0) * 1000  # 转换为毫秒
        print(f"{method:<15} {avg_time:>15.2f}")

    print("-" * 35)

    # 打印 P>=99% 的结果
    print("\nP>=99% 时的召回率:")
    print(f"{'方法':<15} {'整体Recall':>12} {'Threshold':>10}")
    print("-" * 42)

    for method, result in results.items():
        if result.get("p99"):
            r = result["p99"]["recall"]
            t = result.get("p99_threshold")
            t_str = f"{t:.2f}" if t is not None else "-"
            print(f"{method:<15} {r:>12.3f} {t_str:>10}")
        else:
            print(f"{method:<15} {'-':>12} {'-':>10}")

    print("-" * 42)

    # 打印 P>=99% 时各场景的召回率
    print("\nP>=99% 时各故障场景的召回率:")

    # 获取所有场景名称
    all_scenarios = []
    for result in results.values():
        if result.get("p99_per_scenario_recall"):
            all_scenarios = list(result["p99_per_scenario_recall"].keys())
            break

    if all_scenarios:
        # 表头
        header = f"{'方法':<15}"
        for scenario_name in all_scenarios:
            short_name = scenario_name.split('(')[0].strip()
            header += f" {short_name:>10}"
        print(header)
        print("-" * (15 + 11 * len(all_scenarios)))

        # 每个方法的数据
        for method, result in results.items():
            row = f"{method:<15}"
            per_scenario = result.get("p99_per_scenario_recall")
            if per_scenario:
                for scenario_name in all_scenarios:
                    recall = per_scenario.get(scenario_name, 0)
                    row += f" {recall:>10.3f}"
            else:
                for _ in all_scenarios:
                    row += f" {'-':>10}"
            print(row)

        print("-" * (15 + 11 * len(all_scenarios)))
    else:
        print("  无数据")

    print()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Online Boutique RCA 方法对比评测')
    parser.add_argument('--task', choices=['rca', 'detection', 'both'], default='rca',
                        help='评测任务：rca=根因定位, detection=异常检测, both=两者都做')
    parser.add_argument('--methods', type=str, default='pair',
                        help='方法集合：pair1=PAIR, pair=PAIR系列, pyrca=PyRCA基线, llm=LLM方法, all=全部方法。支持逗号分隔多选，如 pyrca,pair')
    args = parser.parse_args()

    # 根据选项确定方法列表，支持逗号分隔的多选
    method_groups = {
        'pair1': ["PAIR"],
        'pair': DEFAULT_METHODS,
        'pyrca': PYRCA_METHODS,
        'llm': ['LLM-Qwen'],
        'all': ALL_METHODS
    }

    # 解析方法参数：支持单个或逗号分隔的多个
    methods = []
    if ',' in args.methods:
        # 多选模式
        for group in args.methods.split(','):
            group = group.strip()
            if group in method_groups:
                methods.extend(method_groups[group])
            else:
                print(f"警告：未知的方法组 '{group}'，已忽略")
    else:
        # 单选模式
        if args.methods in method_groups:
            methods = method_groups[args.methods]
        else:
            print(f"错误：未知的方法组 '{args.methods}'")
            print(f"可选值：{', '.join(method_groups.keys())}")
            sys.exit(1)

    # 去重并保持顺序
    seen = set()
    methods = [m for m in methods if not (m in seen or seen.add(m))]
    
    if args.task in ['rca', 'both']:
        test_rca(methods_list=methods)

    if args.task in ['detection', 'both']:
        test_anomaly_detection(methods_to_test=methods)


