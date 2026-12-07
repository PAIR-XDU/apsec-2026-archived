#!/usr/bin/env python3
"""
PAIR 故障诊断系统

训练流程：
1. 加载所有数据并按调用树路径分桶
2. 对每个桶训练Ridge回归模型
3. 保存模型到文件
"""

import json
import numpy as np
from collections import defaultdict
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
import hashlib
import sys
import os
import pickle
import warnings
import time
import requests

# 抑制scipy的LinAlgWarning
warnings.filterwarnings('ignore', category=RuntimeWarning, module='scipy')
warnings.filterwarnings('ignore', message='Ill-conditioned matrix')
# 抑制sklearn的奇异矩阵警告
warnings.filterwarnings('ignore', message='Singular matrix in solving dual problem')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# 企业微信机器人 Webhook URL
WEIXIN_WEBHOOK_URL = "XXX"


def send_weixin_notification(message):
    """发送企业微信通知"""
    try:
        data = {
            "msgtype": "text",
            "text": {
                "content": message
            }
        }
        response = requests.post(WEIXIN_WEBHOOK_URL, json=data, timeout=5)
        if response.status_code == 200:
            result = response.json()
            if result.get("errcode") == 0:
                return True
        return False
    except Exception:
        return False

# =============================================================================
# One-Hot 编码配置
# =============================================================================

MAX_ONEHOT_CARDINALITY = 20
MIN_ONEHOT_FREQUENCY = 0.01  # 值至少出现在1%的trace中

# 白名单：只有这些叶子字段名会被 one-hot 编码
ONEHOT_FIELDS = {
    'currencyCode', 'currency_code',
    'toCode', 'to_code',
    'userCurrency', 'user_currency',
}


# =============================================================================
# 聚合算子
# =============================================================================

class Aggregator:
    """数值聚合器"""

    # 默认聚合函数
    DEFAULT_AGGREGATIONS = {
        'sum': lambda values: sum(values),
        'mean': lambda values: np.mean(values),
        'max': lambda values: max(values),
        'min': lambda values: min(values),
        'count': lambda values: len(values)
    }

    def __init__(self, aggregations=None):
        """
        Args:
            aggregations: 自定义聚合函数字典 {名称: 函数}
                         如果为None，使用默认聚合函数
        """
        self.aggregations = aggregations or self.DEFAULT_AGGREGATIONS.copy()
        # 注册类型转换器
        self.type_converters = {
            'money': self._convert_money,
        }

    def _convert_money(self, money_obj):
        """将Money类型转换为float"""
        try:
            units = int(money_obj['units']) if isinstance(money_obj['units'], str) else money_obj['units']
            nanos = money_obj['nanos']
            if isinstance(units, (int, float)) and isinstance(nanos, (int, float)):
                return float(units) + float(nanos) / 1e9
        except (ValueError, TypeError, KeyError):
            pass
        return None

    def aggregate(self, values, prefix):
        """
        对数值列表应用聚合函数

        Args:
            values: 数值列表
            prefix: 特征名前缀

        Returns:
            dict: {特征名: 聚合值}
        """
        if not values:
            return {}

        features = {}
        for agg_name, agg_func in self.aggregations.items():
            try:
                features[f"{prefix}.{agg_name}"] = agg_func(values)
            except Exception:
                # 聚合失败时跳过（例如空列表的max）
                pass

        return features

    def aggregate_with_type(self, values, prefix, value_type='numeric'):
        """
        根据值类型进行聚合

        Args:
            values: 值列表
            prefix: 特征名前缀
            value_type: 值类型 ('numeric', 'money')

        Returns:
            dict: {特征名: 聚合值}
        """
        if not values:
            return {}

        # 类型转换
        if value_type in self.type_converters:
            converter = self.type_converters[value_type]
            converted_values = []
            for v in values:
                converted = converter(v)
                if converted is not None:
                    converted_values.append(converted)

            if not converted_values:
                return {}

            values = converted_values

        # 应用聚合
        return self.aggregate(values, prefix)

    def aggregate_exists(self, values, total_count, prefix):
        """
        计算存在性特征

        Args:
            values: 存在的值列表
            total_count: 总数量
            prefix: 特征名前缀

        Returns:
            dict: {特征名: 存在比例}
        """
        exists_ratio = len(values) / total_count if total_count > 0 else 0.0
        return {f"{prefix}.exists": exists_ratio}

    def add_aggregation(self, name, func):
        """动态添加聚合函数"""
        self.aggregations[name] = func


# 全局聚合器实例
_aggregator = Aggregator()


# 聚合后缀常量（用于特征名验证和解析）
AGGREGATE_SUFFIXES = {'.sum', '.mean', '.max', '.min', '.count', '.exists'}


# =============================================================================
# 统一特征提取器（Phase 1 重构）
# =============================================================================

class UnifiedSchemaParser:
    """
    统一的 schema 解析器 - 完全等效于原有的三个函数

    设计原则：
    1. 100% 保持原有逻辑，不做任何优化或改动
    2. 通过参数控制提取模式（数值/字符串/both）
    3. 作为内部实现，原函数作为 wrapper 调用
    """

    def __init__(self, vocabulary=None):
        self.vocabulary = vocabulary or {}
        self.aggregator = _aggregator

    def extract_numeric(self, obj, prefix=""):
        """
        提取数值特征 - 完全等效于 extract_numeric_from_nested
        """
        features = {}

        if obj is None:
            return features

        if isinstance(obj, dict):
            # 识别 protobuf Money 类型
            is_money = False
            if 'units' in obj and 'nanos' in obj:
                converted = self.aggregator._convert_money(obj)
                if converted is not None:
                    features[prefix] = converted
                    is_money = True

            for key, value in obj.items():
                if is_money and key in ('units', 'nanos'):
                    continue
                new_prefix = f"{prefix}.{key}" if prefix else key
                features.update(self.extract_numeric(value, new_prefix))

        elif isinstance(obj, list):
            if not obj:
                return features

            # 数组聚合：字典数组
            if all(isinstance(item, dict) for item in obj):
                # 检测数组元素本身是否都是 Money 类型
                if all('units' in item and 'nanos' in item for item in obj):
                    # 所有元素都是 Money 类型：转换后聚合
                    money_values = []
                    for item in obj:
                        converted = self.aggregator._convert_money(item)
                        if converted is not None:
                            money_values.append(converted)

                    if money_values:
                        features.update(apply_numeric_aggregations(money_values, prefix))
                    return features

                all_fields = set()
                for item in obj:
                    all_fields.update(item.keys())

                for field in all_fields:
                    exists_count = 0
                    field_values = []

                    for item in obj:
                        if field in item:
                            exists_count += 1
                            field_values.append(item[field])

                    field_prefix = f"{prefix}.{field}" if prefix else field

                    # 存在性特征
                    features[f"{field_prefix}.exists"] = float(exists_count) / len(obj)

                    # 递归处理字段值
                    if field_values:
                        if all(isinstance(v, (int, float)) for v in field_values):
                            # 全是标量：直接聚合
                            features.update(apply_numeric_aggregations(field_values, field_prefix))
                        elif all(isinstance(v, dict) and 'units' in v and 'nanos' in v for v in field_values):
                            # 全是 Money 类型：使用类型感知聚合
                            features.update(self.aggregator.aggregate_with_type(field_values, field_prefix, 'money'))
                        else:
                            # 其他情况：递归处理（嵌套字典、数组等）
                            per_element_features = []
                            for v in field_values:
                                elem_features = self.extract_numeric(v, prefix="")
                                per_element_features.append(elem_features)

                            # 收集所有特征名
                            all_feature_names = set()
                            for elem_features in per_element_features:
                                all_feature_names.update(elem_features.keys())

                            # 对每个特征进行二次聚合
                            for feat_name in all_feature_names:
                                feat_values = []
                                for elem_features in per_element_features:
                                    if feat_name in elem_features:
                                        feat_values.append(elem_features[feat_name])

                                if feat_values:
                                    full_feat_name = f"{field_prefix}.{feat_name}" if feat_name else field_prefix
                                    features.update(apply_numeric_aggregations(feat_values, full_feat_name))

                                    # 添加 .exists 特征
                                    exists_ratio = len(feat_values) / len(per_element_features)
                                    features[f"{full_feat_name}.exists"] = exists_ratio

            # 数组聚合：数值数组
            elif all(isinstance(item, (int, float)) for item in obj):
                features.update(apply_numeric_aggregations(obj, prefix))

            # 数组聚合：数组的数组（展平后递归处理）
            elif all(isinstance(item, list) for item in obj):
                flattened = []
                for subarray in obj:
                    flattened.extend(subarray)

                if flattened:
                    nested_features = self.extract_numeric(flattened, prefix=prefix)
                    features.update(nested_features)

        elif isinstance(obj, (int, float)):
            features[prefix] = float(obj)

        return features

    def collect_strings(self, obj, prefix=""):
        """
        收集字符串字段 - 完全等效于 collect_string_fields
        """
        result = {}

        if obj is None:
            return result

        if isinstance(obj, dict):
            for key, value in obj.items():
                new_prefix = f"{prefix}.{key}" if prefix else key
                # 只收集白名单中的字符串字段
                if isinstance(value, str):
                    if key in ONEHOT_FIELDS:
                        result[new_prefix] = value
                elif isinstance(value, dict):
                    result.update(self.collect_strings(value, new_prefix))
                elif isinstance(value, list):
                    result.update(self.collect_strings(value, new_prefix))

        elif isinstance(obj, list):
            if not obj:
                return result
            if all(isinstance(item, dict) for item in obj):
                # 数组中的 dict 项：收集每个 string 字段的值列表
                all_keys = set()
                for item in obj:
                    all_keys.update(item.keys())
                for key in all_keys:
                    vals = []
                    for item in obj:
                        v = item.get(key)
                        if isinstance(v, str):
                            if key in ONEHOT_FIELDS:
                                vals.append(v)
                        elif isinstance(v, dict):
                            sub = self.collect_strings(v, "")
                            for sk, sv in sub.items():
                                sub_prefix = f"{prefix}.{key}.{sk}" if prefix else f"{key}.{sk}"
                                if sub_prefix not in result:
                                    result[sub_prefix] = []
                                if isinstance(sv, list):
                                    result[sub_prefix].extend(sv)
                                else:
                                    result[sub_prefix].append(sv)
                            continue
                    if vals:
                        field_prefix = f"{prefix}.{key}" if prefix else key
                        result[field_prefix] = vals
            elif all(isinstance(item, str) for item in obj):
                result[prefix] = obj

        return result

    def extract_onehot(self, obj, prefix):
        """
        生成 one-hot 特征 - 完全等效于 extract_onehot_features
        """
        features = {}
        str_fields = self.collect_strings(obj)

        for field_path, value in str_fields.items():
            full_path = f"{prefix}.{field_path}"
            if full_path not in self.vocabulary:
                continue

            known_values = self.vocabulary[full_path]
            if isinstance(value, list):
                # 数组中的字符串：值为该 value 出现的次数
                for kv in known_values:
                    features[f"{full_path}={kv}"] = float(value.count(kv))
            else:
                # 标量字符串：匹配为 1.0，不匹配为 0.0
                for kv in known_values:
                    features[f"{full_path}={kv}"] = 1.0 if value == kv else 0.0

        return features


# =============================================================================
# Trace 处理器（Phase 2 重构）
# =============================================================================

class TraceProcessor:
    """
    Trace 处理器 - 一次遍历完成调用树构建和特征提取

    设计原则：
    1. 一次遍历 spans，同时完成：过滤、分组、特征提取、调用树构建
    2. 100% 保持原有逻辑和输出结果
    3. 延迟计算：只在需要时计算哈希和依赖关系
    """

    def __init__(self, trace_spans, vocabulary=None):
        """
        Args:
            trace_spans: 原始 span 列表
            vocabulary: one-hot 词表（可选）
        """
        self.raw_spans = trace_spans
        self.vocabulary = vocabulary
        self.parser = UnifiedSchemaParser(vocabulary=vocabulary)

        # 一次遍历的结果
        self.filtered_spans = []
        self.span_groups = {}  # {(um, dm, op): [spans]}
        self.features = {}
        self.call_tree_lines = []

        # 延迟计算的结果
        self._call_tree_hash = None
        self._candidate_parents = None

        # 执行一次遍历
        self._process()

    def _process(self):
        """一次遍历完成所有工作"""
        # 1. 过滤 spans（等效于 filter_server_spans）
        self.filtered_spans = filter_server_spans(self.raw_spans)

        # 2. 按 (um, dm, op) 分组 + 构建调用树
        sorted_spans = sorted(self.filtered_spans, key=lambda s: s.get('start_time', 0))
        seen_per_parent = defaultdict(set)
        span_groups_temp = defaultdict(list)

        for span in sorted_spans:
            um = span.get('um', 'N/A')
            dm = span.get('dm', 'N/A')
            op = span.get('operation', '').split('/')[-1]
            span_name = f"{um}->{dm}:{op}"
            key = (um, dm, op)

            # 分组
            span_groups_temp[key].append(span)

            # 构建调用树（用于哈希）
            parent_id = span.get('parent_id', '')
            if span_name not in seen_per_parent[parent_id]:
                seen_per_parent[parent_id].add(span_name)
                self.call_tree_lines.append(span_name)

        # 3. 对每组提取特征
        for key, group in span_groups_temp.items():
            um, dm, op = key
            span_name = f"{um}->{dm}:{op}"
            group_sorted = sorted(group, key=lambda x: x.get('start_time', 0))
            self.span_groups[key] = group_sorted

            # 提取特征（等效于 extract_fanout_features）
            self._extract_group_features(group_sorted, span_name)

    def _extract_group_features(self, span_group, span_name):
        """
        提取一组 spans 的特征 - 完全等效于 extract_fanout_features
        """
        # 1. 聚合 duration
        durations = []
        for span in span_group:
            start = span.get('start_time', 0)
            end = span.get('end_time', 0)
            duration_ms = (end - start) / 1_000_000
            durations.append(duration_ms)

        self.features.update(apply_numeric_aggregations(durations, f"{span_name}.duration_ms"))

        # 2. 聚合 req
        req_array = [span.get('req', {}) for span in span_group]
        req_features = self.parser.extract_numeric(req_array, prefix="")
        for field, value in req_features.items():
            # 去掉开头的点（如果有）
            field_clean = field.lstrip('.')
            if field_clean:
                self.features[f"{span_name}.req.{field_clean}"] = value
            else:
                self.features[f"{span_name}.req"] = value

        # 3. 聚合 resp
        resp_array = [span.get('resp', {}) for span in span_group]
        resp_features = self.parser.extract_numeric(resp_array, prefix="")
        for field, value in resp_features.items():
            # 去掉开头的点（如果有）
            field_clean = field.lstrip('.')
            if field_clean:
                self.features[f"{span_name}.resp.{field_clean}"] = value
            else:
                self.features[f"{span_name}.resp"] = value

        # 4. 聚合 one-hot 特征
        if self.vocabulary:
            for role in ('req', 'resp'):
                oh_fields = defaultdict(list)
                for span in span_group:
                    payload = span.get(role, {})
                    if payload:
                        oh = self.parser.extract_onehot(payload, f"{span_name}.{role}")
                        for field, value in oh.items():
                            oh_fields[field].append(value)

                for field, values in oh_fields.items():
                    if values:
                        self.features.update(apply_numeric_aggregations(values, field))

    def get_features(self, expected_features=None):
        """
        获取特征字典 - 等效于 extract_features_from_trace 的返回值
        """
        # 验证所有特征都有聚合后缀或 one-hot 后缀
        invalid_features = []
        for feat_name in self.features.keys():
            has_aggregate = any(feat_name.endswith(suf) for suf in AGGREGATE_SUFFIXES)
            has_onehot = '=' in feat_name
            if not has_aggregate and not has_onehot:
                invalid_features.append(feat_name)

        if invalid_features:
            raise ValueError(f"发现 {len(invalid_features)} 个没有聚合或 one-hot 后缀的特征:\n" +
                           "\n".join(f"  - {f}" for f in invalid_features[:10]))

        # 填充缺失的 .exists 特征
        if expected_features:
            for feat_name in expected_features:
                if '.exists' in feat_name and feat_name not in self.features:
                    self.features[feat_name] = 0.0

        return self.features
    
    def get_call_tree_hash(self):
        """获取调用树哈希 - 等效于 get_call_tree_hash"""
        if self._call_tree_hash is None:
            tree_str = '\n'.join(self.call_tree_lines)
            self._call_tree_hash = hashlib.md5(tree_str.encode()).hexdigest()[:8]
        return self._call_tree_hash

    def get_call_tree_string(self):
        """获取调用树字符串 - 等效于 build_call_tree"""
        return '\n'.join(self.call_tree_lines)


# =============================================================================
# 工具函数
# =============================================================================

def get_aggregation_names(include_exists=True):
    """
    获取聚合函数名称列表

    Args:
        include_exists: 是否包含 'exists' 聚合

    Returns:
        list: 聚合函数名称列表
    """
    agg_names = list(_aggregator.aggregations.keys())
    if include_exists and 'exists' not in agg_names:
        agg_names.append('exists')
    elif not include_exists and 'exists' in agg_names:
        agg_names.remove('exists')
    return agg_names


def apply_numeric_aggregations(values, prefix):
    """向后兼容的包装函数"""
    return _aggregator.aggregate(values, prefix)


def filter_server_spans(trace_spans):
    """过滤掉服务端 span，并修正客户端 span 的 parent_id。

    调用链结构：
      客户端A (frontend->chk, sid=A)
        → 服务端B (N/A->chk, sid=B, parent_id=A)
          → 客户端C (chk->cart, sid=C, parent_id=B)

    过滤后需要把 C 的 parent_id 从 B 改为 A（跳过服务端 span）。
    """
    server_ids = set()
    server_to_client_parent = {}  # server_span_id -> 其 parent_id（即客户端 span）

    for s in trace_spans:
        if s.get('parent_id') and s.get('um') in (None, 'None', 'N/A', ''):
            sid = s['span_id']
            server_ids.add(sid)
            server_to_client_parent[sid] = s.get('parent_id')

    result = []
    for s in trace_spans:
        if s['span_id'] in server_ids:
            continue
        pid = s.get('parent_id')
        if pid and pid in server_to_client_parent:
            s = dict(s)
            s['parent_id'] = server_to_client_parent[pid]
        result.append(s)
    return result




def build_vocabulary(bucket_file):
    """扫描桶文件，构建低基数字符串字段的词表"""
    field_values = defaultdict(lambda: defaultdict(int))
    trace_count = 0
    parser = UnifiedSchemaParser()

    with open(bucket_file, 'r') as f:
        for line in f:
            trace_spans = json.loads(line)
            trace_count += 1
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
                        if isinstance(value, list):
                            for v in value:
                                field_values[full_path][v] += 1
                        else:
                            field_values[full_path][value] += 1

    # 过滤：基数 <= MAX 且每个值频率 >= MIN
    vocabulary = {}
    min_count = max(1, int(trace_count * MIN_ONEHOT_FREQUENCY))

    for full_path, value_counts in field_values.items():
        if len(value_counts) > MAX_ONEHOT_CARDINALITY:
            continue
        # 过滤低频值
        filtered_vals = [v for v, c in value_counts.items() if c >= min_count]
        if filtered_vals:
            vocabulary[full_path] = sorted(filtered_vals)

    return vocabulary




def _is_same_field_different_agg(feat_a, feat_b):
    """判断两个特征是否仅因聚合函数不同或 one-hot 编码值不同而被区分

    支持嵌套聚合：items.price.sum.sum 和 items.price.sum.mean 应该被识别为同一字段
    """
    # 去掉 =VALUE 后缀（one-hot 编码）
    base_a_oh = feat_a.rsplit('=', 1)[0] if '=' in feat_a else feat_a
    base_b_oh = feat_b.rsplit('=', 1)[0] if '=' in feat_b else feat_b

    # 同一字段的不同 one-hot 值
    if '=' in feat_a and '=' in feat_b and base_a_oh == base_b_oh:
        return True

    # 去掉最后一个聚合后缀，得到基础字段名
    def strip_last_agg_suffix(feat):
        for suf in AGGREGATE_SUFFIXES:
            if feat.endswith(suf):
                return feat[:-len(suf)]
        return feat

    base_a = strip_last_agg_suffix(base_a_oh)
    base_b = strip_last_agg_suffix(base_b_oh)

    # 如果去掉最后一个聚合后缀后相同，则是同一字段的不同聚合
    if base_a == base_b and base_a != base_a_oh and base_b != base_b_oh:
        return True

    return False


def build_candidate_parents(trace_spans, vocabulary=None):
    """
    构建父节点候选集（全量 fan-out）

    规则 2.1 请求侧依赖：
    - 其直接上游调用方请求载荷中的所有字段
    - 其逻辑前序兄弟节点响应载荷中的所有字段
    - 当前请求载荷内部除自身以外的其他所有字段

    规则 2.2 响应侧依赖：
    - 当前服务实例自身的请求载荷中的所有字段
    - 其调用的所有下游服务响应载荷中的所有字段
    - 当前响应载荷内部除自身以外的其他所有字段
    """
    trace_spans = filter_server_spans(trace_spans)
    span_map = {s['span_id']: s for s in trace_spans}
    parser = UnifiedSchemaParser(vocabulary=vocabulary)

    # 按 (um, dm, op) 分组
    span_groups = defaultdict(list)
    for span in trace_spans:
        um = span.get('um', 'N/A')
        dm = span.get('dm', 'N/A')
        op = span.get('operation', '').split('/')[-1]
        key = (um, dm, op)
        span_groups[key].append(span)

    # 构建特征到span的映射
    feature_to_span = {}
    span_to_features = defaultdict(lambda: {'req': [], 'resp': []})

    # 提取所有特征并建立映射
    for (um, dm, op), group in span_groups.items():
        span_name = f"{um}->{dm}:{op}"
        # 使用第一个 span 作为代表（用于父子关系）
        representative_span = group[0]
        representative_id = representative_span['span_id']

        # 提取聚合特征名 - req
        req_features = parser.extract_numeric(representative_span.get('req', {}))
        for field in req_features.keys():
            base = f"{span_name}.req.{field}" if field else f"{span_name}.req"
            for agg in get_aggregation_names(include_exists=True):
                feature_name = f"{base}.{agg}"
                feature_to_span[feature_name] = representative_span
                span_to_features[representative_id]['req'].append(feature_name)

        # 提取聚合特征名 - resp
        resp_features = parser.extract_numeric(representative_span.get('resp', {}))
        for field in resp_features.keys():
            base = f"{span_name}.resp.{field}" if field else f"{span_name}.resp"
            for agg in get_aggregation_names(include_exists=True):
                feature_name = f"{base}.{agg}"
                feature_to_span[feature_name] = representative_span
                span_to_features[representative_id]['resp'].append(feature_name)

        # duration 聚合特征
        for agg in get_aggregation_names(include_exists=False):
            feature_name = f"{span_name}.duration_ms.{agg}"
            feature_to_span[feature_name] = representative_span

        # one-hot 聚合特征
        if vocabulary:
            for role in ('req', 'resp'):
                payload = representative_span.get(role, {})
                if payload:
                    oh = parser.extract_onehot(payload, f"{span_name}.{role}")
                    for oh_field in oh.keys():
                        for agg in get_aggregation_names(include_exists=False):
                            feature_name = f"{oh_field}.{agg}"
                            feature_to_span[feature_name] = representative_span
                            span_to_features[representative_id][role].append(feature_name)

    # 构建父子关系映射
    children_map = defaultdict(list)
    for span in trace_spans:
        parent_id = span.get('parent_id')
        if parent_id and parent_id in span_map:
            children_map[parent_id].append(span['span_id'])

    # 按时间排序
    sorted_spans = sorted(trace_spans, key=lambda s: s.get('start_time', 0))

    parent_map = {}

    # 为每个特征构建候选父节点
    for feature_name, span in feature_to_span.items():
        span_id = span['span_id']
        parts = feature_name.split('.')

        if len(parts) < 2:
            continue

        role = parts[1]  # 'req' or 'resp'

        candidates = []

        if role == 'req':
            # ===== 规则 2.1: 请求侧依赖 =====

            # 1. 其直接上游调用方请求载荷中的所有字段
            parent_span_id = span.get('parent_id')
            if parent_span_id and parent_span_id in span_map:
                candidates.extend(span_to_features[parent_span_id]['req'])

            # 2. 其逻辑前序兄弟节点响应载荷中的所有字段
            if parent_span_id and parent_span_id in children_map:
                siblings = children_map[parent_span_id]
                current_idx = next((i for i, s in enumerate(sorted_spans) if s['span_id'] == span_id), -1)

                for sibling_id in siblings:
                    if sibling_id == span_id:
                        continue
                    sibling_idx = next((i for i, s in enumerate(sorted_spans) if s['span_id'] == sibling_id), -1)
                    if sibling_idx < current_idx:
                        candidates.extend(span_to_features[sibling_id]['resp'])

            # 3. 当前请求载荷内部除自身以外的其他所有字段
            for other_field in span_to_features[span_id]['req']:
                if other_field != feature_name and not _is_same_field_different_agg(feature_name, other_field):
                    candidates.append(other_field)

        elif role == 'resp':
            # ===== 规则 2.2: 响应侧依赖 =====

            # 1. 当前服务实例自身的请求载荷中的所有字段
            candidates.extend(span_to_features[span_id]['req'])

            # 2. 其调用的所有下游服务响应载荷中的所有字段
            if span_id in children_map:
                for child_id in children_map[span_id]:
                    candidates.extend(span_to_features[child_id]['resp'])

            # 3. 当前响应载荷内部除自身以外的其他所有字段
            for other_field in span_to_features[span_id]['resp']:
                if other_field != feature_name and not _is_same_field_different_agg(feature_name, other_field):
                    candidates.append(other_field)

        # 去重
        parent_map[feature_name] = list(set(candidates))

    return parent_map


# =============================================================================
# 流式处理
# =============================================================================

def stream_traces(filename):
    """流式读取traces"""
    traces_buffer = defaultdict(list)
    completed_traces = set()

    with open(filename, 'r') as f:
        for line in f:
            if not line.strip():
                continue

            span = json.loads(line)
            tid = span.get('trace_id', '')
            if not tid or tid in completed_traces:
                continue

            traces_buffer[tid].append(span)

            # 定期清理buffer
            if len(traces_buffer) > 50000:
                for old_tid in list(traces_buffer.keys())[:10000]:
                    yield old_tid, traces_buffer[old_tid]
                    del traces_buffer[old_tid]
                    completed_traces.add(old_tid)

    # 输出剩余traces
    for tid, spans in traces_buffer.items():
        yield tid, spans


def train_single_model(X, y, alpha=3.0, poly=None):
    """训练单个Ridge模型"""
    if len(X) < 10:
        return None

    try:
        # 应用多项式变换（如果需要）
        if poly is not None:
            X = poly.fit_transform(X)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)

        train_r2 = model.score(X_train, y_train)
        val_r2 = model.score(X_val, y_val)

        # 计算残差统计（用于异常检测）
        residuals = y_val - model.predict(X_val)
        median_r = np.median(residuals)
        mad = np.median(np.abs(residuals - median_r))
        sigma = 1.4826 * mad  # MAD到标准差的转换系数

        return {
            'model': model,
            'poly': poly,
            'train_r2': train_r2,
            'val_r2': val_r2,
            'coef': model.coef_,
            'intercept': model.intercept_,
            'median_r': median_r,
            'sigma': sigma
        }
    except Exception as e:
        return None


def identify_passthrough_nodes(linear_models):
    """
    识别透传节点（完全按照PAIR论文）

    透传节点定义：
    - R² > 0.9999（几乎完美拟合）
    - 只有一个系数≈1.0，其他系数≈0
    - 截距≈0

    参数：
    - linear_models: 第一轮训练的模型字典

    返回：透传节点集合
    """
    passthrough_nodes = set()

    for target_feature, info in linear_models.items():
        # 常量模型不是透传节点
        if info.get('is_constant', False):
            continue

        # 检查是否为透传节点
        if info['val_r2'] > 0.9999:
            coefs = info['coef']
            intercept = abs(info['intercept'])

            # 找到绝对值最大的系数
            max_coef_idx = np.argmax(np.abs(coefs))
            max_coef = coefs[max_coef_idx]

            # 检查是否满足透传条件：
            # 1. 最大系数≈1.0
            # 2. 截距≈0
            # 3. 其他系数之和≈0
            if (abs(max_coef - 1.0) < 0.0001 and
                intercept < 0.0001 and
                np.sum(np.abs(coefs)) - abs(max_coef) < 0.0001):
                passthrough_nodes.add(target_feature)

    return passthrough_nodes


def prune_passthrough_from_parents(parent_map, passthrough_nodes, all_feature_names):
    """
    剔除透传节点的影响（完全按照PAIR论文）

    规则：
    1. 透传节点不得作为同span内同侧载荷的其他节点的父节点
    2. 透传节点不得作为同span内同侧载荷的其他节点的子节点

    "同span内同侧载荷"指：
    - 同一个span（如 frontend->service:Op）
    - 同一侧（都是req或都是resp）

    返回：剪枝后的父节点映射
    """
    pruned_parent_map = {}

    for target_feature in all_feature_names:
        if target_feature not in parent_map:
            pruned_parent_map[target_feature] = []
            continue

        parent_features = parent_map[target_feature]

        # 解析target的span和role
        target_parts = target_feature.split('.')
        if len(target_parts) < 2:
            pruned_parent_map[target_feature] = parent_features
            continue

        target_span_key = target_parts[0]  # "um->dm:op"
        target_role = target_parts[1]      # "req" or "resp" or "duration_ms"

        # 过滤父节点：移除同span同侧的透传节点
        filtered_parents = []
        for parent in parent_features:
            parent_parts = parent.split('.')
            if len(parent_parts) < 2:
                filtered_parents.append(parent)
                continue

            parent_span_key = parent_parts[0]
            parent_role = parent_parts[1]

            # 如果父节点是透传节点，且与target在同一span同一侧，则剔除
            if parent in passthrough_nodes:
                if parent_span_key == target_span_key and parent_role == target_role:
                    # 同span同侧的透传节点，剔除
                    continue

            filtered_parents.append(parent)

        pruned_parent_map[target_feature] = filtered_parents

    return pruned_parent_map


def learn_causal_graph_from_data(bucket_features, all_feature_names, method='pc'):
    """从训练数据中学习因果图

    Args:
        bucket_features: 特征数据列表
        all_feature_names: 所有特征名列表
        method: 'pc' 或 'lingam'

    Returns:
        causal_graph: {child: [parent1, parent2, ...]} 字典
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    # 转换为 DataFrame
    df = pd.DataFrame(bucket_features).fillna(0)
    feature_names = list(df.columns)

    # 标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(df.values)

    # 运行因果发现算法
    if method == 'pc':
        return run_pc_algorithm(X, feature_names)
    elif method == 'lingam':
        return run_lingam_algorithm(X, feature_names)
    else:
        raise ValueError(f"未知的因果发现方法: {method}")


def run_pc_algorithm(X, feature_names, alpha=0.05):
    """运行 PC 算法"""
    try:
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.cit import fisherz
    except ImportError:
        raise RuntimeError("需要安装 causal-learn: pip install causal-learn")

    try:
        cg = pc(X, alpha, fisherz, verbose=False)
    except Exception as e:
        print(f"    PC 失败 ({type(e).__name__}): 返回空图")
        return {feat: [] for feat in feature_names}

    # 提取边
    causal_graph = {feat: [] for feat in feature_names}
    n = len(feature_names)

    for i in range(n):
        for j in range(n):
            if i != j and cg.G.graph[i, j] == 1:  # i -> j
                parent = feature_names[i]
                child = feature_names[j]
                causal_graph[child].append(parent)

    return causal_graph


def run_lingam_algorithm(X, feature_names, threshold=0.1):
    """运行 LiNGAM 算法"""
    try:
        from causallearn.search.FCMBased import lingam
    except ImportError:
        raise RuntimeError("需要安装 causal-learn: pip install causal-learn")

    try:
        model = lingam.ICALiNGAM()
        model.fit(X)
    except Exception as e:
        print(f"    LiNGAM 失败 ({type(e).__name__}): 返回空图")
        return {feat: [] for feat in feature_names}

    # 提取边
    causal_graph = {feat: [] for feat in feature_names}
    adjacency_matrix = model.adjacency_matrix_
    n = len(feature_names)

    for i in range(n):
        for j in range(n):
            if abs(adjacency_matrix[i, j]) > threshold:
                parent = feature_names[i]
                child = feature_names[j]
                causal_graph[child].append(parent)

    return causal_graph


def train_bucket_from_file(bucket_file, linear_only=False, causal_discovery='rule'):
    """
    第二遍：从桶文件读取并训练（完全按照PAIR论文的两轮流程）

    第一轮：训练线性模型，识别透传节点
    第二轮：剔除透传节点影响，重新训练需要多项式的模型

    Args:
        bucket_file: 桶文件路径
        linear_only: 如果为True，则只使用线性回归，不尝试多项式特征（PAIR-L）
        causal_discovery: 因果发现方法 ('rule', 'pc', 'lingam')

    Returns:
        (models, elapsed_time, vocabulary, causal_graph)
    """
    start_time = time.time()

    # 第零步：构建字符串词表
    print("  [0/4] 构建字符串词表...", end='', flush=True)
    vocab_start = time.time()
    vocabulary = build_vocabulary(bucket_file)
    vocab_time = time.time() - vocab_start
    if vocabulary:
        print(f" 完成 ({len(vocabulary)} 个字段, {vocab_time:.1f}s)")
        for field_path, values in sorted(vocabulary.items()):
            print(f"        {field_path}: {len(values)} values {values}")
    else:
        print(f" 完成 (无字符串字段, {vocab_time:.1f}s)")

    bucket_features = []
    parent_map = None
    trace_spans_example = None

    # 第一步：加载数据
    print("  [1/4] 加载数据...", end='', flush=True)
    load_start = time.time()
    with open(bucket_file, 'r') as f:
        for line in f:
            trace_spans = json.loads(line)
            processor = TraceProcessor(trace_spans, vocabulary)
            features = processor.get_features()
            bucket_features.append(features)

            if trace_spans_example is None:
                trace_spans_example = trace_spans

    load_time = time.time() - load_start
    print(f" 完成 ({len(bucket_features):,} 样本, {load_time:.1f}s)")

    if len(bucket_features) < 50:
        return {}, time.time() - start_time, vocabulary, None

    # 获取所有特征名
    all_feature_names = set()
    for feat in bucket_features:
        all_feature_names.update(feat.keys())

    all_feature_names = sorted(all_feature_names)

    # 填充缺失的 .exists 特征为 0.0（保持训练和诊断一致）
    exists_features = [f for f in all_feature_names if '.exists' in f]
    if exists_features:
        for feat in bucket_features:
            for exists_feat in exists_features:
                if exists_feat not in feat:
                    feat[exists_feat] = 0.0

    # 第1.5步：确定父节点映射
    if causal_discovery == 'rule':
        # Rule-based: 使用调用链启发式规则
        print("  [1.5/4] 构建候选父节点 (rule-based)...", end='', flush=True)
        parent_start = time.time()
        parent_map = build_candidate_parents(trace_spans_example, vocabulary)
        parent_time = time.time() - parent_start
        edge_count = sum(len(parents) for parents in parent_map.values())
        print(f" 完成 ({edge_count} 条边, {parent_time:.1f}s)")
    else:
        # PC/LiNGAM: 先学习因果图
        print(f"  [1.5/4] 因果发现 ({causal_discovery.upper()})...", end='', flush=True)
        causal_start = time.time()
        try:
            parent_map = learn_causal_graph_from_data(
                bucket_features,
                all_feature_names,
                method=causal_discovery
            )
            causal_time = time.time() - causal_start
            edge_count = sum(len(parents) for parents in parent_map.values())
            print(f" 完成 ({edge_count} 条边, {causal_time:.1f}s)")
        except Exception as e:
            causal_time = time.time() - causal_start
            print(f" 失败 ({causal_time:.1f}s): {e}")
            # 因果发现失败，返回空模型
            return {}, time.time() - start_time, vocabulary, None
    print()

    # 第二步：第一轮训练 - 识别透传节点
    print(f"  [2/4] 第一轮训练：识别透传节点 (共 {len(all_feature_names)} 个特征)...")
    round1_start = time.time()
    linear_models = {}
    processed = 0
    linear_model_count = 0
    poly_model_count = 0

    for target_feature in all_feature_names:
        processed += 1

        # 显示进度
        if processed % 10 == 0 or processed == len(all_feature_names):
            progress = processed / len(all_feature_names) * 100
            elapsed = time.time() - round1_start
            print(f"        进度: {processed}/{len(all_feature_names)} ({progress:.1f}%), 已用时 {elapsed:.1f}s", end='\r', flush=True)

        parent_features = parent_map.get(target_feature, [])

        # 如果没有父节点，训练常量模型
        if not parent_features:
            # 收集 y 数据
            y_data = []
            for feat in bucket_features:
                if target_feature not in feat:
                    continue
                y_val = feat[target_feature]
                if not np.isnan(y_val):
                    y_data.append(y_val)

            if len(y_data) < 10:
                continue

            y = np.array(y_data)
            constant_value = np.mean(y)
            y_var = np.var(y)
            sigma = np.sqrt(y_var) if y_var > 1e-10 else 1e-6

            # 计算R²：R² = 1 - SS_res / SS_tot
            y_pred = np.full_like(y, constant_value)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            if ss_tot > 1e-10:
                r2 = 0.0  # 不适用常量模型
            else:
                r2 = 1.0  # 数据无方差，完美拟合

            # 创建常量模型
            info = {
                'is_constant': True,
                'constant_value': constant_value,
                'sigma': sigma,
                'val_r2': r2,
                'train_r2': r2,
                'parent_features': [],
                'X_data': [],
                'y_data': y_data,
                'use_poly': False,
                'is_passthrough': False,
                'model': None,
                'poly': None,
                'coef': [],
                'intercept': constant_value,
                'median_r': 0.0
            }
            linear_models[target_feature] = info
            linear_model_count += 1
            continue

        # 收集数据
        X_data = []
        y_data = []

        for feat in bucket_features:
            if target_feature not in feat:
                continue

            y_val = feat[target_feature]
            x_vals = [feat.get(p, np.nan) for p in parent_features]

            if np.isnan(x_vals).any() or np.isnan(y_val):
                continue

            X_data.append(x_vals)
            y_data.append(y_val)

        if len(X_data) < 10:
            continue

        X = np.array(X_data)
        y = np.array(y_data)

        # 检查 y 是否为常量（方差 ≈ 0）
        y_var = np.var(y)
        if y_var < 1e-10:
            # 常量特征：创建特殊的常量模型
            constant_value = np.mean(y)
            info = {
                'is_constant': True,
                'constant_value': constant_value,
                'sigma': 1e-6,  # 很小的 sigma，使得任何偏离都会产生高 z-score
                'val_r2': 1.0,  # 常量模型的 R² 定义为 1.0
                'train_r2': 1.0,
                'parent_features': parent_features,
                'X_data': X_data,
                'y_data': y_data,
                'use_poly': False,
                'is_passthrough': False,
                'model': None,
                'poly': None,
                'coef': np.zeros(len(parent_features)),
                'intercept': constant_value,
                'median_r': 0.0
            }
            linear_models[target_feature] = info
            continue

        # 训练线性模型
        info = train_single_model(X, y)
        if info is None:
            continue

        info['parent_features'] = parent_features
        info['X_data'] = X_data  # 保存原始数据，避免重新收集
        info['y_data'] = y_data
        info['use_poly'] = False
        info['is_passthrough'] = False
        info['is_constant'] = False

        linear_models[target_feature] = info

    round1_time = time.time() - round1_start
    print(f"        第一轮完成，用时 {round1_time:.1f}s，训练了 {len(linear_models)} 个线性模型" + " " * 20)
    print()

    # 第三步：识别透传节点并剪枝
    print(f"  [3/4] 识别透传节点并剪枝...", end='', flush=True)
    prune_start = time.time()
    passthrough_nodes = identify_passthrough_nodes(linear_models)
    pruned_parent_map = prune_passthrough_from_parents(parent_map, passthrough_nodes, all_feature_names)
    prune_time = time.time() - prune_start
    print(f" 完成 (识别出 {len(passthrough_nodes)} 个透传节点, {prune_time:.1f}s)")

    # 第四步：第二轮训练 - 使用剪枝后的父节点，尝试多项式
    print(f"  [4/4] 第二轮训练：优化非透传模型...")
    round2_start = time.time()
    final_models = {}
    processed = 0
    passthrough_count = 0
    linear_count = 0
    poly_count = 0
    retrained_count = 0
    filtered_count = 0
    constant_count = 0

    for target_feature in all_feature_names:
        if target_feature not in linear_models:
            continue

        processed += 1

        # 显示进度
        if processed % 10 == 0 or processed == len(linear_models):
            progress = processed / len(linear_models) * 100
            elapsed = time.time() - round2_start
            print(f"        进度: {processed}/{len(linear_models)} ({progress:.1f}%), 已用时 {elapsed:.1f}s", end='\r', flush=True)

        linear_info = linear_models[target_feature]

        # 情况0：如果是常量模型，检查R²后决定是否保存
        if linear_info.get('is_constant', False):
            linear_info['pruned_parents'] = linear_info['parent_features']
            if linear_info['val_r2'] > 0.999:
                final_models[target_feature] = linear_info
                constant_count += 1
            else:
                filtered_count += 1
            continue

        # 情况1：如果是透传节点，直接使用线性模型
        if target_feature in passthrough_nodes:
            # 找到透传的父节点
            coefs = linear_info['coef']
            max_coef_idx = np.argmax(np.abs(coefs))
            passthrough_parent = linear_info['parent_features'][max_coef_idx]

            linear_info['is_passthrough'] = True
            linear_info['passthrough_parent'] = passthrough_parent
            linear_info['pruned_parents'] = [passthrough_parent]

            if linear_info['val_r2'] > 0.9:  # 应用R²过滤
                final_models[target_feature] = linear_info
                passthrough_count += 1
            else:
                filtered_count += 1
            continue

        # 情况2：如果线性模型已经足够好（R²>0.99），直接使用
        if linear_info['val_r2'] > 0.99:
            linear_info['pruned_parents'] = linear_info['parent_features']

            if linear_info['val_r2'] > 0.9:  # 应用R²过滤
                final_models[target_feature] = linear_info
                linear_count += 1
            else:
                filtered_count += 1
            continue

        # 情况3：检查父节点是否被剪枝
        original_parents = linear_info['parent_features']
        pruned_parents = pruned_parent_map.get(target_feature, [])

        if set(original_parents) == set(pruned_parents):
            # 父节点没变，尝试多项式提升（除非指定了 linear_only）
            if not linear_only and len(pruned_parents) <= 100:  # 限制特征数，避免多项式爆炸
                X = np.array(linear_info['X_data'])
                y = np.array(linear_info['y_data'])

                # 特征数 = n(线性) + n(平方) + n*(n-1)/2(交叉乘积)
                n_features = X.shape[1]
                poly_feature_count = n_features + n_features + (n_features * (n_features - 1)) // 2

                if poly_feature_count <= 5000:  # 限制多项式特征数
                    info_poly = train_single_model(X, y, poly=PolynomialFeatures(degree=2, include_bias=False))
                    if info_poly is not None and info_poly['val_r2'] > linear_info['val_r2']:
                        info_poly['parent_features'] = original_parents
                        info_poly['pruned_parents'] = original_parents
                        info_poly['use_poly'] = True
                        info_poly['is_passthrough'] = False

                        if info_poly['val_r2'] > 0.9:  # 应用R²过滤
                            final_models[target_feature] = info_poly
                            poly_count += 1
                        else:
                            filtered_count += 1
                        continue

            # 多项式没有提升或不适用（或指定了 linear_only），使用线性模型
            linear_info['pruned_parents'] = original_parents
            if linear_info['val_r2'] > 0.9:  # 应用R²过滤
                final_models[target_feature] = linear_info
                linear_count += 1
            else:
                filtered_count += 1
        else:
            # 情况4：父节点被剪枝，需要重新训练
            if not pruned_parents:
                # 没有父节点了，跳过
                filtered_count += 1
                continue

            # 重新收集数据
            X_data = []
            y_data = []

            for feat in bucket_features:
                if target_feature not in feat:
                    continue

                y_val = feat[target_feature]
                x_vals = [feat.get(p, np.nan) for p in pruned_parents]

                if np.isnan(x_vals).any() or np.isnan(y_val):
                    continue

                X_data.append(x_vals)
                y_data.append(y_val)

            if len(X_data) < 10:
                # 数据不足，使用原始线性模型
                linear_info['pruned_parents'] = original_parents
                if linear_info['val_r2'] > 0.9:  # 应用R²过滤
                    final_models[target_feature] = linear_info
                    linear_count += 1
                else:
                    filtered_count += 1
                continue

            X = np.array(X_data)
            y = np.array(y_data)

            # 重新训练线性模型
            info_new = train_single_model(X, y)
            if info_new is None:
                linear_info['pruned_parents'] = original_parents
                if linear_info['val_r2'] > 0.9:  # 应用R²过滤
                    final_models[target_feature] = linear_info
                    linear_count += 1
                else:
                    filtered_count += 1
                continue

            info_new['parent_features'] = pruned_parents
            info_new['pruned_parents'] = pruned_parents
            info_new['use_poly'] = False
            info_new['is_passthrough'] = False

            if info_new['val_r2'] > 0.99:
                # 新模型已经足够好
                if info_new['val_r2'] > 0.9:  # 应用R²过滤
                    final_models[target_feature] = info_new
                    retrained_count += 1
                else:
                    filtered_count += 1
            else:
                # 尝试多项式
                if len(pruned_parents) <= 100:
                    # 特征数 = n(线性) + n(平方) + n*(n-1)/2(交叉乘积)
                    n_features = X.shape[1]
                    poly_feature_count = n_features + n_features + (n_features * (n_features - 1)) // 2

                    if poly_feature_count <= 5000:
                        info_poly = train_single_model(X, y, poly=PolynomialFeatures(degree=2, include_bias=False))
                        if info_poly is not None and info_poly['val_r2'] > info_new['val_r2']:
                            info_poly['parent_features'] = pruned_parents
                            info_poly['pruned_parents'] = pruned_parents
                            info_poly['use_poly'] = True
                            info_poly['is_passthrough'] = False

                            if info_poly['val_r2'] > 0.9:  # 应用R²过滤
                                final_models[target_feature] = info_poly
                                retrained_count += 1
                            else:
                                filtered_count += 1
                            continue

                # 使用新的线性模型
                if info_new['val_r2'] > 0.9:  # 应用R²过滤
                    final_models[target_feature] = info_new
                    retrained_count += 1
                else:
                    filtered_count += 1

    round2_time = time.time() - round2_start
    print(f"        第二轮完成，用时 {round2_time:.1f}s" + " " * 50)
    print(f"        模型分类: 常量={constant_count}, 透传={passthrough_count}, 线性={linear_count}, 多项式={poly_count}, 重训练={retrained_count}, 过滤={filtered_count}")
    print()

    # 返回结果（parent_map 就是因果图）
    total_time = time.time() - start_time
    return final_models, total_time, vocabulary, parent_map


# =============================================================================
# PAIR 诊断系统
# =============================================================================

class PAIRDiagnosisSystem:
    """PAIR 故障诊断系统 - 封装训练和诊断的完整流程"""

    def __init__(self, data_file=None, model_file='pair_models.pkl', buckets_dir='pair_buckets'):
        self.data_file = data_file
        self.model_file = model_file
        self.buckets_dir = buckets_dir
        self.bucket_manager = None

    def split_buckets(self, force_rebuild=False):
        """分桶操作"""
        bucket_metadata_file = os.path.join(self.buckets_dir, 'bucket_metadata.pkl')

        # 检查是否需要分桶
        if not force_rebuild and os.path.exists(bucket_metadata_file):
            print(f"分桶数据已存在: {self.buckets_dir}")
            self._load_buckets(bucket_metadata_file)
            return True

        if not self.data_file:
            print("错误: 需要提供数据文件")
            return False

        print("=" * 80)
        print("数据分桶")
        print("=" * 80)
        print()

        self._split_buckets()
        return True

    def load_model(self):
        """加载已有模型"""
        if not os.path.exists(self.model_file):
            print(f"错误: 模型文件不存在 {self.model_file}")
            return False

        print(f"加载模型: {self.model_file}")
        self.bucket_manager = BucketManager.load(self.model_file)
        return self.bucket_manager is not None

    def train(self, linear_only=False, causal_discovery='rule'):
        """训练模型（需要先分桶）

        Args:
            linear_only: 是否只使用线性回归（PAIR-L）
            causal_discovery: 因果发现方法 ('rule', 'pc', 'lingam')
        """
        train_start_time = time.time()

        # 检查是否已有分桶数据
        bucket_metadata_file = os.path.join(self.buckets_dir, 'bucket_metadata.pkl')
        if not os.path.exists(bucket_metadata_file):
            print(f"错误: 分桶数据不存在，请先运行分桶操作")
            return False

        # 加载分桶数据
        if not self.bucket_manager:
            self._load_buckets(bucket_metadata_file)

        print("=" * 80)
        print("PAIR 模型训练")
        print("=" * 80)
        print(f"因果发现方法: {causal_discovery}")
        print()

        # 训练模型
        self._train_models(linear_only, causal_discovery)

        # 保存模型
        print("[3] 保存模型...")
        self.bucket_manager.save(self.model_file)

        # 计算总用时
        total_time = time.time() - train_start_time

        # 统计结果
        total_buckets = len(self.bucket_manager.bucket_models)
        total_models = sum(len(models) for models in self.bucket_manager.bucket_models.values())
        config_str = f"线性回归" if linear_only else "非线性回归"

        # 发送训练完成通知
        send_weixin_notification(
            f"✅ PAIR 训练完成\n"
            f"模型: {self.model_file}\n"
            f"回归: {config_str}\n"
            f"因果发现: {causal_discovery.upper()}\n"
            f"桶数: {total_buckets}\n"
            f"模型数: {total_models}\n"
            f"用时: {total_time:.1f}s"
        )

        return True

    def _split_buckets(self):
        """分桶"""
        print(f"[1] 流式分桶到目录: {self.buckets_dir}")

        # 创建或清空分桶目录
        if os.path.exists(self.buckets_dir):
            import shutil
            print(f"  清空已有分桶目录...")
            shutil.rmtree(self.buckets_dir)

        os.makedirs(self.buckets_dir, exist_ok=True)

        # 流式分桶
        self.bucket_manager = BucketManager()
        bucket_files = {}
        trace_count = 0

        for tid, trace_spans in stream_traces(self.data_file):
            trace_count += 1
            if trace_count % 100000 == 0:
                print(f"  已处理 {trace_count:,} traces", end='\r', file=sys.stderr)

            bucket_id = self.bucket_manager.add_trace(trace_spans)

            # 写入该桶的临时文件
            if bucket_id not in bucket_files:
                bucket_files[bucket_id] = open(f"{self.buckets_dir}/{bucket_id}.jsonl", 'w')

            bucket_files[bucket_id].write(json.dumps(trace_spans) + '\n')

        # 关闭所有文件
        for f in bucket_files.values():
            f.close()

        print(f"\n  完成！共 {trace_count:,} traces, {len(self.bucket_manager.bucket_counts)} 个桶")

        # 保存分桶元数据
        bucket_metadata_file = os.path.join(self.buckets_dir, 'bucket_metadata.pkl')
        print(f"\n  保存分桶元数据到: {bucket_metadata_file}")
        with open(bucket_metadata_file, 'wb') as f:
            pickle.dump({
                'bucket_counts': dict(self.bucket_manager.bucket_counts),
                'bucket_examples': self.bucket_manager.bucket_examples,
                'bucket_trees': self.bucket_manager.bucket_trees,
                'source_file': self.data_file,
                'timestamp': time.time()
            }, f)

        # 显示桶分布
        self._show_bucket_distribution()

    def _load_buckets(self, bucket_metadata_file):
        """加载已有分桶"""
        print(f"[1] 使用已有分桶: {self.buckets_dir}")
        print(f"  (使用 --rebuild-buckets 强制重新分桶)")

        with open(bucket_metadata_file, 'rb') as f:
            metadata = pickle.load(f)

        self.bucket_manager = BucketManager()
        self.bucket_manager.bucket_counts = defaultdict(int, metadata['bucket_counts'])
        self.bucket_manager.bucket_examples = metadata['bucket_examples']
        self.bucket_manager.bucket_trees = metadata.get('bucket_trees', {})

        print(f"  源文件: {metadata['source_file']}")
        print(f"  分桶时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(metadata['timestamp']))}")
        print(f"  总traces: {sum(self.bucket_manager.bucket_counts.values()):,}")
        print(f"  桶数量: {len(self.bucket_manager.bucket_counts)}")
        print()

    def _show_bucket_distribution(self):
        """显示桶分布"""
        print()
        print("桶分布:")
        total_traces = sum(self.bucket_manager.bucket_counts.values())
        for bucket_id, count in sorted(self.bucket_manager.bucket_counts.items(), key=lambda x: -x[1])[:50]:
            percentage = count / total_traces * 100
            tree = self.bucket_manager.get_tree(bucket_id)
            tree_summary = ' -> '.join(tree.split('\n')[:3])
            if len(tree.split('\n')) > 3:
                tree_summary += ' ...'
            print(f"  {bucket_id}: {count:>7,} traces ({percentage:5.2f}%) | {tree_summary}")

        if len(self.bucket_manager.bucket_counts) > 50:
            print(f"  ... (还有 {len(self.bucket_manager.bucket_counts) - 50} 个桶)")
        print()

    def _train_models(self, linear_only=False, causal_discovery='rule'):
        """训练模型

        Args:
            linear_only: 是否只使用线性回归
            causal_discovery: 因果发现方法 ('rule', 'pc', 'lingam')
        """
        print("[2] 逐桶训练模型...")
        print()

        bucket_times = {}

        # 确定要训练的桶
        sorted_buckets = sorted(self.bucket_manager.bucket_counts.items(), key=lambda x: -x[1])
        print(f"训练所有 {len(sorted_buckets)} 个桶")

        # 过滤掉样本不足的桶
        valid_buckets = [(bid, cnt) for bid, cnt in sorted_buckets if cnt >= 100]
        print(f"有效桶数: {len(valid_buckets)} (样本≥100)")
        print()

        total_train_start = time.time()
        trained_count = 0

        for bucket_id, count in valid_buckets:
            trained_count += 1
            print("=" * 80)
            print(f"桶 {bucket_id} ({trained_count}/{len(valid_buckets)})")
            print("=" * 80)
            print(f"  样本数: {count:,}")

            # 显示调用树
            tree = self.bucket_manager.get_tree(bucket_id)
            if tree:
                tree_lines = tree.split('\n')[:3]
                print("  调用树:")
                for line in tree_lines:
                    print(f"    {line}")
                if len(tree.split('\n')) > 3:
                    print(f"    ... (还有 {len(tree.split('\n')) - 3} 行)")
            print()

            # 从文件训练
            bucket_file = os.path.join(self.buckets_dir, f"{bucket_id}.jsonl")
            models, elapsed_time, vocab, causal_graph = train_bucket_from_file(
                bucket_file,
                linear_only=linear_only,
                causal_discovery=causal_discovery
            )
            self.bucket_manager.set_models(bucket_id, models)
            self.bucket_manager.set_vocabulary(bucket_id, vocab)
            self.bucket_manager.set_causal_graph(bucket_id, causal_graph)
            bucket_times[bucket_id] = elapsed_time

            # 特征统计
            self._show_training_stats(models, elapsed_time, causal_graph)

        # 显示训练总结
        self._show_training_summary(valid_buckets, bucket_times, time.time() - total_train_start)

    def _show_training_stats(self, models, elapsed_time, causal_graph=None):
        """显示训练统计

        Args:
            models: 训练的模型字典
            elapsed_time: 训练耗时
            causal_graph: 因果图（可选）
        """
        if models:
            print(f"  训练完成: {len(models)} 个模型")

            # 统计模型类型
            passthrough_count = sum(1 for m in models.values() if m.get('is_passthrough', False))
            poly_count = sum(1 for m in models.values() if m.get('use_poly', False))
            linear_count = len(models) - passthrough_count - poly_count

            print(f"  模型类型: 透传={passthrough_count}, 线性={linear_count}, 多项式={poly_count}")

            # 显示因果图统计
            if causal_graph:
                edge_count = sum(len(parents) for parents in causal_graph.values())
                print(f"  因果图: {edge_count} 条边")

            # 显示模型质量统计
            r2_scores = [m['val_r2'] for m in models.values()]
            if r2_scores:
                print(f"  R² 统计: 平均={np.mean(r2_scores):.4f}, 中位数={np.median(r2_scores):.4f}, 最小={np.min(r2_scores):.4f}, 最大={np.max(r2_scores):.4f}")

                # 统计R²分布
                excellent = sum(1 for r2 in r2_scores if r2 > 0.9)
                good = sum(1 for r2 in r2_scores if 0.7 < r2 <= 0.9)
                fair = sum(1 for r2 in r2_scores if 0.5 < r2 <= 0.7)
                poor = sum(1 for r2 in r2_scores if r2 <= 0.5)
                print(f"  R² 分布: 优秀(>0.9)={excellent}, 良好(0.7-0.9)={good}, 一般(0.5-0.7)={fair}, 较差(≤0.5)={poor}")
        else:
            print(f"  训练失败: 无有效模型")

        print(f"  桶训练耗时: {elapsed_time:.1f}s")
        print()

    def _show_training_summary(self, valid_buckets, bucket_times, total_train_time):
        """显示训练总结"""
        print("=" * 80)
        print("训练总结")
        print("=" * 80)
        print(f"  总训练时间: {total_train_time:.1f}s ({total_train_time/60:.1f}分钟)")
        print(f"  训练桶数: {len(valid_buckets)}")
        if len(valid_buckets) > 0:
            print(f"  平均每桶耗时: {total_train_time/len(valid_buckets):.1f}s")

        # 显示最慢的5个桶
        if bucket_times:
            print("\n  最慢的5个桶:")
            sorted_times = sorted(bucket_times.items(), key=lambda x: -x[1])[:5]
            for i, (bid, t) in enumerate(sorted_times, 1):
                cnt = self.bucket_manager.bucket_counts[bid]
                print(f"    {i}. 桶 {bid}: {t:.1f}s ({cnt:,} 样本)")
        print()

    def show_model_details(self):
        """显示模型详情"""
        if not self.bucket_manager:
            print("错误: 未加载模型")
            return

        print("\n" + "=" * 80)
        print("模型详情")
        print("=" * 80)

        for bucket_id, models in sorted(self.bucket_manager.bucket_models.items(),
                                       key=lambda x: -len(x[1]))[:10]:
            print(f"\n桶 {bucket_id}:")
            tree = self.bucket_manager.get_tree(bucket_id)
            if tree:
                tree_lines = tree.split('\n')[:3]
                for line in tree_lines:
                    print(f"  {line}")
                if len(tree.split('\n')) > 3:
                    print(f"  ... (还有 {len(tree.split('\n')) - 3} 行)")

            print(f"\n  共 {len(models)} 个模型")

            # 统计模型类型
            passthrough_count = sum(1 for m in models.values() if m.get('is_passthrough', False))
            poly_count = sum(1 for m in models.values() if m.get('use_poly', False))
            linear_count = len(models) - passthrough_count - poly_count
            print(f"  模型类型: 透传={passthrough_count}, 线性={linear_count}, 多项式={poly_count}")

            # Top 5 模型
            sorted_models = sorted(models.items(), key=lambda x: -x[1]['val_r2'])[:5]
            print("\n  Top 5 模型:")
            for i, (target_feat, result) in enumerate(sorted_models, 1):
                is_passthrough = result.get('is_passthrough', False)
                use_poly = result.get('use_poly', False)

                model_type = ""
                if is_passthrough:
                    model_type = " [透传]"
                elif use_poly:
                    model_type = " [多项式]"

                print(f"    {i}. {target_feat}{model_type}")
                print(f"       R² = {result['val_r2']:.4f}")

                if is_passthrough:
                    passthrough_parent = result.get('passthrough_parent', 'unknown')
                    print(f"       透传自: {passthrough_parent}")
                else:
                    coef = result['coef']
                    intercept = result['intercept']

                    if 'poly_features' in result:
                        parent_feats = result['poly_features']
                    else:
                        parent_feats = result.get('pruned_parents', result['parent_features'])

                    coef_list = [(abs(c), c, f) for c, f in zip(coef, parent_feats)]
                    coef_list.sort(reverse=True)

                    print(f"       方程: {target_feat} = {intercept:.4f}")
                    for _, c, f in coef_list[:5]:
                        if abs(c) > 0.001:
                            print(f"              {c:+.6f} * {f}")

                    if len(coef_list) > 5:
                        print(f"              ... (还有 {len(coef_list) - 5} 个系数)")
                print()

    def diagnose(self, fault_file, no_rootness=False):
        """诊断故障"""
        if not self.bucket_manager:
            print("错误: 未加载模型")
            return None

        print("="*80)
        print("PAIR 故障诊断")
        print("="*80)
        print()

        # 检查文件
        if not os.path.exists(fault_file):
            print(f"错误: 找不到故障文件 {fault_file}")
            return None

        print(f"  已加载 {len(self.bucket_manager.bucket_models)} 个桶的模型")
        print()

        # 流式读取故障数据
        fault_traces_dict = self._load_fault_data(fault_file)
        print()

        # 按桶分组故障traces
        fault_by_bucket = self._group_faults_by_bucket(fault_traces_dict)

        # 显示桶分布
        self._show_fault_distribution(fault_by_bucket)

        # 诊断每个桶
        all_results = self._diagnose_all_buckets(fault_by_bucket, no_rootness)

        # 分析根因
        self._analyze_root_causes(all_results, fault_traces_dict)

        return all_results

    def _load_fault_data(self, fault_file):
        """流式读取故障数据"""
        print(f"流式读取故障数据: {fault_file}")

        traces = {}
        span_count = 0

        with open(fault_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue

                span = json.loads(line)
                trace_id = span.get('trace_id')
                if trace_id:
                    if trace_id not in traces:
                        traces[trace_id] = []
                    traces[trace_id].append(span)
                    span_count += 1

        print(f"  读取完成: {len(traces):,} traces, {span_count:,} spans")
        return traces

    def _group_faults_by_bucket(self, fault_traces_dict):
        """按桶分组故障traces"""
        print("按桶分组故障traces...")
        fault_by_bucket = {}
        processed = 0

        for trace_id, trace in fault_traces_dict.items():
            processor = TraceProcessor(trace, vocabulary=None)
            bucket_id = processor.get_call_tree_hash()
            if bucket_id:
                if bucket_id not in fault_by_bucket:
                    fault_by_bucket[bucket_id] = []
                fault_by_bucket[bucket_id].append(trace)
            processed += 1
            if processed % 1000 == 0:
                print(f"\r  已处理 {processed:,}/{len(fault_traces_dict):,} traces", end='', flush=True)

        print(f"\r  完成: {len(fault_traces_dict):,} traces 分到 {len(fault_by_bucket)} 个桶" + " " * 20)
        print()

        return fault_by_bucket

    def _show_fault_distribution(self, fault_by_bucket):
        """显示故障数据桶分布"""
        print("故障数据桶分布 (Top 10):")
        sorted_buckets = sorted(fault_by_bucket.items(), key=lambda x: len(x[1]), reverse=True)

        for i, (bucket_id, traces) in enumerate(sorted_buckets[:10], 1):
            tree = self.bucket_manager.get_tree(bucket_id)
            if tree:
                path_length = len(tree.split('\n'))
                tree_lines = tree.split('\n')[:2]
                tree_preview = ' -> '.join(tree_lines)
                if path_length > 2:
                    tree_preview += ' ...'
                print(f"  {i:2}. 桶 {bucket_id}: {len(traces):,} traces, 路径长度={path_length}")
                print(f"      {tree_preview}")
            else:
                print(f"  {i:2}. 桶 {bucket_id}: {len(traces):,} traces")
        print()

    def _diagnose_all_buckets(self, fault_by_bucket, no_rootness):
        """诊断所有桶"""
        print("诊断各桶...")
        all_results = []
        diagnosed_count = 0

        sorted_buckets = sorted(fault_by_bucket.items(), key=lambda x: len(x[1]), reverse=True)

        for bucket_id, fault_traces in sorted_buckets:
            if bucket_id not in self.bucket_manager.bucket_models:
                continue

            diagnosed_count += 1
            total_to_diagnose = sum(1 for bid, _ in sorted_buckets if bid in self.bucket_manager.bucket_models)
            print(f"  诊断桶 {bucket_id} ({diagnosed_count}/{total_to_diagnose})...", end='', flush=True)

            result = self.bucket_manager.diagnose_bucket(
                bucket_id,
                fault_traces,
                verbose=False,
                no_rootness=no_rootness
            )

            if result:
                all_results.append(result)
                print(f" 完成 ({result['fault_count']} 样本)")
            else:
                print(f" 跳过")

        print()
        return all_results

    def _analyze_root_causes(self, all_results, fault_traces_dict):
        """分析根因"""
        print(f"\n{'='*80}")
        print("跨桶根因分析")
        print(f"{'='*80}")

        # 合并所有桶的 z_scores 和 rootness
        all_features = {}
        for result in all_results:
            bucket_id = result['bucket_id']
            for feature, rootness_score in result['rootness'].items():
                z_score = result['z_scores'].get(feature, 0)
                if feature not in all_features:
                    all_features[feature] = {
                        'buckets': [],
                        'max_rootness': rootness_score,
                        'max_z_score': z_score,
                        'total_rootness': rootness_score,
                        'total_z_score': z_score
                    }
                else:
                    all_features[feature]['max_rootness'] = max(all_features[feature]['max_rootness'], rootness_score)
                    all_features[feature]['max_z_score'] = max(all_features[feature]['max_z_score'], z_score)
                    all_features[feature]['total_rootness'] += rootness_score
                    all_features[feature]['total_z_score'] += z_score

                all_features[feature]['buckets'].append({
                    'bucket_id': bucket_id,
                    'rootness': rootness_score,
                    'z_score': z_score,
                    'fault_count': result['fault_count'],
                    'path_length': result['path_length']
                })

        # 按最大 rootness 排序
        sorted_features = sorted(all_features.items(),
                                key=lambda x: x[1]['max_rootness'],
                                reverse=True)

        print(f"\n根因排名 (Top 20，按最大Rootness排序):")
        print("-" * 120)
        print(f"{'排名':<4} {'特征':<60} {'最大Rootness':>12} {'最大Z-Score':>12} {'出现桶数':>10}")
        print("-" * 120)

        for i, (feature, info) in enumerate(sorted_features[:20], 1):
            bucket_count = len(info['buckets'])
            print(f"{i:<4} {feature:<60} {info['max_rootness']:>12.4f} {info['max_z_score']:>12.4f} {bucket_count:>10}")

            if bucket_count <= 5:
                for bucket_info in info['buckets']:
                    bid = bucket_info['bucket_id']
                    r = bucket_info['rootness']
                    z = bucket_info['z_score']
                    print(f"     └─ 桶 {bid}: rootness={r:.4f}, z-score={z:.4f}")

        if len(sorted_features) > 20:
            print(f"  ... (还有 {len(sorted_features)-20} 个特征)")

        print("-" * 120)

        if sorted_features:
            top_feature = sorted_features[0][0]
            top_info = sorted_features[0][1]
            print(f"\n>>> 根因定位: {top_feature}")
            print(f"    最大Rootness: {top_info['max_rootness']:.4f}")
            print(f"    最大Z-Score: {top_info['max_z_score']:.4f}")
            print(f"    出现在 {len(top_info['buckets'])} 个桶中")

        # 总结
        print(f"\n{'='*80}")
        print("诊断总结")
        print(f"{'='*80}")
        print(f"  总故障traces: {len(fault_traces_dict):,}")
        print(f"  涉及桶数: {len(all_results)}")
        print(f"  发现异常特征数: {len(all_features)}")
        print()


# =============================================================================
# 桶管理器
# =============================================================================

class BucketManager:
    """管理所有桶的数据和模型"""

    def __init__(self):
        self.bucket_counts = defaultdict(int)
        self.bucket_examples = {}
        self.bucket_trees = {}
        self.bucket_vocabularies = {}
        self.bucket_models = {}
        self.bucket_causal_graphs = {}  # 新增：存储因果图
        self.version = '4.2'  # 版本号升级

    def add_trace(self, trace_spans):
        """添加一个 trace 到对应的桶"""
        processor = TraceProcessor(trace_spans, vocabulary=None)
        bucket_id = processor.get_call_tree_hash()
        self.bucket_counts[bucket_id] += 1

        # 保存示例和调用树（只保存第一个）
        if bucket_id not in self.bucket_examples:
            self.bucket_examples[bucket_id] = trace_spans
            self.bucket_trees[bucket_id] = processor.get_call_tree_string()

        return bucket_id

    def get_tree(self, bucket_id):
        """获取桶的调用树字符串"""
        if bucket_id in self.bucket_trees:
            return self.bucket_trees[bucket_id]
        elif bucket_id in self.bucket_examples:
            processor = TraceProcessor(self.bucket_examples[bucket_id], vocabulary=None)
            tree = processor.get_call_tree_string()
            self.bucket_trees[bucket_id] = tree
            return tree
        return None

    def set_models(self, bucket_id, models):
        """设置桶的模型"""
        self.bucket_models[bucket_id] = models

    def set_vocabulary(self, bucket_id, vocabulary):
        """设置桶的词表"""
        self.bucket_vocabularies[bucket_id] = vocabulary

    def set_causal_graph(self, bucket_id, causal_graph):
        """设置桶的因果图"""
        if causal_graph is not None:
            self.bucket_causal_graphs[bucket_id] = causal_graph

    def save(self, filename='pair_models.pkl'):
        """保存到文件"""
        model_data = {
            'bucket_models': {},
            'bucket_examples': self.bucket_examples,
            'bucket_vocabularies': self.bucket_vocabularies,
            'bucket_trees': self.bucket_trees,
            'bucket_causal_graphs': self.bucket_causal_graphs,  # 保存因果图
            'version': self.version
        }

        # 只保存模型参数，不保存sklearn对象（减小文件大小）
        for bucket_id, models in self.bucket_models.items():
            model_data['bucket_models'][bucket_id] = {}

            for target_feat, info in models.items():
                # 提取关键信息
                saved_info = {
                    'coef': info['coef'].tolist() if isinstance(info['coef'], np.ndarray) else info['coef'],
                    'intercept': float(info['intercept']),
                    'val_r2': float(info['val_r2']),
                    'train_r2': float(info.get('train_r2', 0)),
                    'median_r': float(info.get('median_r', 0)),
                    'sigma': float(info.get('sigma', 1e-8)),
                    'parent_features': info['parent_features'],
                    'pruned_parents': info.get('pruned_parents', info['parent_features']),
                    'use_poly': info.get('use_poly', False),
                    'is_passthrough': info.get('is_passthrough', False),
                }

                # 保存透传父节点
                if 'passthrough_parent' in info:
                    saved_info['passthrough_parent'] = info['passthrough_parent']

                # 保存多项式转换器对象（如果使用了多项式）
                if info.get('use_poly', False) and info.get('poly') is not None:
                    saved_info['poly_transformer'] = info['poly']

                model_data['bucket_models'][bucket_id][target_feat] = saved_info

        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"\n模型已保存到: {filename}")
        file_size = os.path.getsize(filename) / (1024 * 1024)
        print(f"文件大小: {file_size:.2f} MB")

        # 统计透传节点数量
        total_models = 0
        passthrough_models = 0
        for models in self.bucket_models.values():
            total_models += len(models)
            passthrough_models += sum(1 for m in models.values() if m.get('is_passthrough', False))

        print(f"总模型数: {total_models}")
        print(f"透传节点: {passthrough_models} ({passthrough_models/total_models*100:.1f}%)")

    def diagnose_bucket(self, bucket_id, fault_traces, verbose=False, no_rootness=False):
        """诊断单个桶"""
        models = self.bucket_models.get(bucket_id)
        if not models:
            return None

        vocabulary = self.bucket_vocabularies.get(bucket_id)
        causal_graph = self.bucket_causal_graphs.get(bucket_id)  # 获取因果图
        tree = self.get_tree(bucket_id)
        path_length = len(tree.split('\n')) if tree else 0

        if verbose:
            print(f"\n{'='*80}")
            print(f"桶 {bucket_id}")
            print(f"{'='*80}")
            if tree:
                tree_lines = tree.split('\n')[:5]
                print("  调用树:")
                for line in tree_lines:
                    print(f"    {line}")
                if path_length > 5:
                    print(f"    ... (还有 {path_length - 5} 行)")
            if causal_graph:
                edge_count = sum(len(parents) for parents in causal_graph.values())
                print(f"  因果图: {edge_count} 条边")

        # 提取故障特征
        if verbose:
            print(f"\n  提取故障特征...")

        expected_features = set()
        for target_feat, model_info in models.items():
            expected_features.add(target_feat)
            if 'parent_features' in model_info:
                expected_features.update(model_info['parent_features'])

        fault_features = []
        for trace in fault_traces:
            processor = TraceProcessor(trace, vocabulary)
            feat = processor.get_features(expected_features=expected_features)
            if feat:
                fault_features.append(feat)

        if verbose:
            print(f"  故障样本数: {len(fault_features)}")

        if len(fault_features) == 0:
            if verbose:
                print("  无有效故障样本，跳过")
            return None

        # 计算残差
        if verbose:
            print(f"  计算残差...")
        residuals = self._compute_residuals(models, fault_features)
        if verbose:
            print(f"  有残差的特征数: {len(residuals)}")

        if len(residuals) == 0:
            if verbose:
                print("  无有效残差，跳过")
            return None

        # 计算 z-score
        if verbose:
            print(f"  计算 z-score...")
        z_scores = self._compute_z_scores(models, residuals)
        if verbose:
            print(f"  z-score 数: {len(z_scores)}")

        # 计算 rootness
        if verbose:
            print(f"  计算 rootness...")
        rootness = self._compute_rootness(z_scores, models, no_rootness, causal_graph)

        return {
            'bucket_id': bucket_id,
            'z_scores': z_scores,
            'rootness': rootness,
            'fault_count': len(fault_features),
            'path_length': path_length,
            'tree': tree
        }

    def _compute_residuals(self, models, fault_features):
        """计算残差"""
        residuals = {}

        for features in fault_features:
            for target_feature, model_info in models.items():
                if target_feature not in features:
                    continue

                y_true = features[target_feature]

                # 常量模型：直接使用常量值预测
                if model_info.get('is_constant', False):
                    y_pred = model_info.get('constant_value', model_info.get('intercept', 0))
                # 透传节点
                elif model_info.get('is_passthrough', False):
                    passthrough_parent = model_info.get('passthrough_parent')
                    if passthrough_parent and passthrough_parent in features:
                        y_pred = features[passthrough_parent]
                    else:
                        continue
                else:
                    parent_features = model_info.get('pruned_parents', model_info.get('parent_features', []))

                    # 检查父特征是否都存在
                    if not all(p in features for p in parent_features):
                        continue

                    # 构建特征向量
                    X = np.array([[features[p] for p in parent_features]])

                    # 应用多项式变换（使用保存的转换器）
                    if model_info.get('use_poly', False):
                        poly = model_info.get('poly_transformer')
                        if poly is not None:
                            X = poly.transform(X)
                        else:
                            # 没有保存转换器，跳过该模型
                            continue

                    # 预测
                    coef = model_info.get('coef')
                    intercept = model_info.get('intercept')
                    if coef is not None and intercept is not None:
                        coef = np.array(coef) if not isinstance(coef, np.ndarray) else coef
                        if X.shape[1] != len(coef):
                            continue
                        y_pred = np.dot(X[0], coef) + intercept
                    else:
                        continue

                # 计算残差
                residual = y_true - y_pred
                if target_feature not in residuals:
                    residuals[target_feature] = []
                residuals[target_feature].append(residual)

        return residuals

    def _compute_z_scores(self, models, residuals):
        """计算 z-score"""
        z_scores = {}

        for feature, residual_list in residuals.items():
            if feature not in models:
                continue

            model_info = models[feature]
            median_r = model_info.get('median_r', 0)
            sigma = model_info.get('sigma', 1)

            if sigma < 1e-6:
                sigma = 1e-6

            z_list = [(r - median_r) / sigma for r in residual_list]
            z_scores[feature] = np.mean(np.abs(z_list))

        return z_scores

    def _compute_rootness(self, z_scores, models, no_rootness=False, causal_graph=None):
        """计算 rootness 分数"""
        if no_rootness:
            return z_scores

        rootness = {}

        for feature, z_score in z_scores.items():
            # 如果提供了因果图，优先使用因果图
            if causal_graph is not None:
                parent_features = causal_graph.get(feature, [])
            elif feature in models:
                model_info = models[feature]
                parent_features = model_info.get('pruned_parents', model_info.get('parent_features', []))
            else:
                rootness[feature] = z_score
                continue

            if not parent_features:
                rootness[feature] = z_score
                continue

            parent_z_scores = [z_scores.get(p, 0) for p in parent_features]
            max_parent_z = max(parent_z_scores) if parent_z_scores else 0

            rootness[feature] = z_score - max_parent_z

        return rootness

    @classmethod
    def load(cls, filename='pair_models.pkl'):
        """从文件加载"""
        if not os.path.exists(filename):
            return None

        with open(filename, 'rb') as f:
            model_data = pickle.load(f)

        manager = cls()
        manager.bucket_models = model_data.get('bucket_models', {})
        manager.bucket_examples = model_data.get('bucket_examples', {})
        manager.bucket_vocabularies = model_data.get('bucket_vocabularies', {})
        manager.bucket_trees = model_data.get('bucket_trees', {})
        manager.bucket_causal_graphs = model_data.get('bucket_causal_graphs', {})  # 加载因果图
        manager.version = model_data.get('version', 'unknown')

        # 计算 bucket_counts
        for bucket_id in manager.bucket_examples.keys():
            manager.bucket_counts[bucket_id] = 1  # 至少有一个示例

        print(f"已加载模型: {filename}")
        print(f"  版本: {manager.version}")
        print(f"  桶数量: {len(manager.bucket_models)}")

        total_models = sum(len(models) for models in manager.bucket_models.values())
        print(f"  总模型数: {total_models}")

        # 显示因果图统计
        if manager.bucket_causal_graphs:
            total_edges = sum(sum(len(parents) for parents in cg.values())
                            for cg in manager.bucket_causal_graphs.values())
            print(f"  因果图: {len(manager.bucket_causal_graphs)} 个桶, {total_edges} 条边")

        return manager


# =============================================================================
# 主程序
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description='PAIR 故障诊断系统')
    parser.add_argument('--train', action='store_true', help='训练模式：训练模型（需要先有分桶数据）')
    parser.add_argument('--diagnose', type=str, help='诊断模式：诊断故障文件')
    parser.add_argument('--data', default='ob_normal_traffic_v2.jsonl', help='训练数据文件')
    parser.add_argument('--model', default='pair_models.pkl', help='模型文件路径')
    parser.add_argument('--buckets-dir', default='pair_buckets', help='分桶数据目录（持久化）')
    parser.add_argument('--rebuild-buckets', action='store_true', help='重新分桶（单独使用时只分桶，配合--train时分桶后训练）')
    parser.add_argument('--show', action='store_true', help='显示详细的模型方程')
    parser.add_argument('--linear-only', action='store_true',
                        help='仅使用线性回归，不用多项式特征（PAIR-L）')
    parser.add_argument('--no-rootness', action='store_true',
                        help='不做 rootness 减法，直接按 z-score 排序（PAIR-Z）')
    parser.add_argument('--causal-discovery', choices=['rule', 'pc', 'lingam'],
                        default='rule',
                        help='因果结构发现方法：rule=基于规则（默认），pc=PC算法，lingam=LiNGAM')
    args = parser.parse_args()

    print("=" * 80)
    print("PAIR 故障诊断系统")
    print("=" * 80)
    print()

    # 创建诊断系统
    system = PAIRDiagnosisSystem(
        data_file=args.data,
        model_file=args.model,
        buckets_dir=args.buckets_dir
    )

    # 分桶
    if args.rebuild_buckets:
        system.split_buckets(force_rebuild=True)

    # 训练
    if args.train:
        system.train(linear_only=args.linear_only, causal_discovery=args.causal_discovery)

    # 诊断
    if args.diagnose:
        if not system.bucket_manager:
            system.load_model()
        system.diagnose(args.diagnose, no_rootness=args.no_rootness)
        return

    # 默认：加载并显示模型
    if system.load_model():
        if args.show:
            system.show_model_details()
        else:
            print("\n模型已加载。")
            print("  使用 --show 查看模型详情")
            print("  使用 --train 重新训练")


if __name__ == '__main__':
    main()


# =============================================================================
# 用于异常检测的辅助函数
# =============================================================================

def compute_trace_z_scores(bucket_manager, trace_spans, return_max_only=True):
    """
    计算单个trace的z-scores（用于异常检测）

    Args:
        bucket_manager: BucketManager实例
        trace_spans: trace的span列表
        return_max_only: 如果为True，只返回最大z-score；如果为False，返回所有z-scores字典

    Returns:
        如果return_max_only=True: 最大z-score（float），如果无法诊断返回0
        如果return_max_only=False: z-scores字典 {feature_name: z_score}，如果无法诊断返回{}
    """
    # 先用None词表确定桶ID
    processor_temp = TraceProcessor(trace_spans, None)
    bucket_id = processor_temp.get_call_tree_hash()

    # 检查该桶是否有模型
    if bucket_id not in bucket_manager.bucket_models:
        return 0.0 if return_max_only else {}

    # 使用该桶的词表
    vocabulary = bucket_manager.bucket_vocabularies.get(bucket_id, {})

    # 用正确的词表重新提取特征
    processor = TraceProcessor(trace_spans, vocabulary)
    features = processor.get_features()

    # 检查该桶是否有模型
    if bucket_id not in bucket_manager.bucket_models:
        return 0.0 if return_max_only else {}

    models = bucket_manager.bucket_models[bucket_id]

    # 填充缺失的特征（关键：对于模型中的特征，如果trace中不存在，填充默认值）
    for target_feature in models.keys():
        if target_feature not in features:
            # 对于 .exists 特征，缺失表示不存在，填充 0.0
            if '.exists' in target_feature:
                features[target_feature] = 0.0

    # 计算残差
    residuals = {}
    for target_feature, model_info in models.items():
        if target_feature not in features:
            continue

        y_true = features[target_feature]

        # 常量模型
        if model_info.get('is_constant', False):
            y_pred = model_info.get('constant_value', model_info.get('intercept', 0))
        # 透传节点
        elif model_info.get('is_passthrough', False):
            passthrough_parent = model_info.get('passthrough_parent')
            if passthrough_parent and passthrough_parent in features:
                y_pred = features[passthrough_parent]
            else:
                continue
        else:
            parent_features = model_info.get('pruned_parents', model_info.get('parent_features', []))

            if not all(p in features for p in parent_features):
                continue

            X = np.array([[features[p] for p in parent_features]])

            # 应用多项式变换（使用保存的转换器）
            if model_info.get('use_poly', False):
                poly = model_info.get('poly_transformer')
                if poly is not None:
                    X = poly.transform(X)
                else:
                    # 没有保存转换器，跳过该模型
                    continue

            coef = model_info.get('coef')
            intercept = model_info.get('intercept')
            if coef is not None and intercept is not None:
                coef = np.array(coef) if not isinstance(coef, np.ndarray) else coef
                if X.shape[1] != len(coef):
                    continue
                # 处理稀疏矩阵
                if hasattr(X, 'toarray'):
                    X = X.toarray()
                y_pred = np.dot(X[0], coef) + intercept
            else:
                continue

        residual = y_true - y_pred
        residuals[target_feature] = residual

    if not residuals:
        return 0.0 if return_max_only else {}

    # 计算z-scores
    z_scores = {}
    for feature, residual in residuals.items():
        model_info = models[feature]
        median_r = model_info.get('median_r', 0)
        sigma = model_info.get('sigma', 1)

        if sigma < 1e-6:
            sigma = 1e-6

        z = abs((residual - median_r) / sigma)
        z_scores[feature] = z

    # 返回结果
    if return_max_only:
        return max(z_scores.values()) if z_scores else 0.0
    else:
        return z_scores


def compute_trace_max_z(bucket_manager, trace_spans):
    """
    计算单个trace的最大z-score（用于异常检测）

    这是 compute_trace_z_scores 的便捷包装函数
    """
    return compute_trace_z_scores(bucket_manager, trace_spans, return_max_only=True)


def compute_trace_all_z(bucket_manager, trace_spans):
    """
    计算单个trace的所有特征z-score（用于调试）

    这是 compute_trace_z_scores 的便捷包装函数
    """
    return compute_trace_z_scores(bucket_manager, trace_spans, return_max_only=False)


