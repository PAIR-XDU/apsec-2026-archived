#!/usr/bin/env python3
"""
Online Boutique 正常流量 + 故障流量数据生成器
- 正常流量: 6小时, 约。。30000个用户会话
- 故障流量: 5种故障类型，各5分钟, 约3000个用户会话
"""

import argparse
import asyncio
import httpx
import random
import json
import os

from datetime import datetime, timedelta

FRONTEND_URL = "http://localhost:8080"
SPAN_COLLECTOR_URL = "http://localhost:8120"
FAULT_DIR = "/tmp/ob-faults"

NORMAL_DURATION_SECONDS = 6 * 60 * 60
NORMAL_TARGET_REQUESTS = 3000

FAULT_DURATION_SECONDS = 5 * 60
FAULT_TARGET_REQUESTS = 300

PRODUCT_IDS = [
    "OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O", "L9ECAV7KIM",
    "2ZYFJ3GM2N", "0PUK6V6EV0", "LS4PSXUNUM", "9SIQT8TOJO", "6E92ZMYYFZ"
]

CURRENCIES = ["USD", "EUR", "CAD", "JPY", "GBP", "TRY"]

FAULT_DESCRIPTIONS = {
    "fault_a": "货币转换5%偏差 (currencyservice)",
    "fault_b": "邮编归零 (checkoutservice)",
    "fault_c": "运费+$2 (shippingservice)",
    "fault_d": "购物车随机丢商品 (checkoutservice)",
    "fault_e": "总价不含运费 (checkoutservice)",
}

FAULTS = [
    ("fault_a", "ob_fault_a_v2.jsonl"),
    ("fault_b", "ob_fault_b_v2.jsonl"),
    ("fault_c", "ob_fault_c_v2.jsonl"),
    ("fault_d", "ob_fault_d_v2.jsonl"),
    ("fault_e", "ob_fault_e_v2.jsonl"),
]


ALL_TARGETS = ["normal"] + [f[0] for f in FAULTS]
FAULT_FILE_MAP = {name: fname for name, fname in FAULTS}


def enable_fault(name):
    """通过创建文件标志启用故障"""
    os.makedirs(FAULT_DIR, exist_ok=True)
    with open(os.path.join(FAULT_DIR, name), 'w') as f:
        f.write('1')
    print(f"  已启用 {name}: {FAULT_DESCRIPTIONS[name]}")


def disable_fault(name):
    path = os.path.join(FAULT_DIR, name)
    if os.path.exists(path):
        os.remove(path)
    print(f"  已禁用 {name}")


def clear_all_faults():
    if os.path.exists(FAULT_DIR):
        for f in os.listdir(FAULT_DIR):
            os.remove(os.path.join(FAULT_DIR, f))
    print("  已清除所有故障标志")


async def do_user_session(client: httpx.AsyncClient):
    """模拟一个完整的用户会话: 浏览 -> 加购 -> 结账"""
    try:
        # 1. 浏览首页
        await client.get(f"{FRONTEND_URL}/", timeout=10.0)

        # 2. 随机切换货币 (30%概率)
        if random.random() < 0.3:
            currency = random.choice(CURRENCIES)
            await client.post(f"{FRONTEND_URL}/setCurrency",
                              data={"currency_code": currency}, timeout=10.0,
                              follow_redirects=True)

        # 3. 浏览1-3个商品
        products_to_view = random.sample(PRODUCT_IDS, k=random.randint(1, 3))
        for pid in products_to_view:
            await client.get(f"{FRONTEND_URL}/product/{pid}", timeout=10.0)

        # 4. 加购1-2个商品
        products_to_add = random.sample(products_to_view, k=min(len(products_to_view), random.randint(1, 2)))
        for pid in products_to_add:
            qty = random.randint(1, 5)
            await client.post(f"{FRONTEND_URL}/cart",
                              data={"product_id": pid, "quantity": str(qty)},
                              timeout=10.0, follow_redirects=True)

        # 5. 查看购物车
        await client.get(f"{FRONTEND_URL}/cart", timeout=10.0)

        # 6. 结账 (80%概率)
        if random.random() < 0.8:
            await client.post(f"{FRONTEND_URL}/cart/checkout", data={
                "email": f"user{random.randint(1,9999)}@example.com",
                "street_address": f"{random.randint(1,999)} Main St",
                "zip_code": str(random.randint(10000, 99999)),
                "city": "Springfield",
                "state": "IL",
                "country": "USA",
                "credit_card_number": "4111111111111111",
                "credit_card_expiration_month": str(random.randint(1, 12)),
                "credit_card_expiration_year": "2028",
                "credit_card_cvv": str(random.randint(100, 999)),
            }, timeout=15.0, follow_redirects=True)

        return True
    except Exception as e:
        return False


async def collect_spans(client: httpx.AsyncClient):
    try:
        resp = await client.get(f"{SPAN_COLLECTOR_URL}/", timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"Failed to collect spans: {e}")
        return []


async def generate_data(output_file, target_requests, fault_name=None):
    """通用数据生成函数，直接使用微服务产生的真实时间戳"""
    session_count = 0
    total_span_count = 0
    batch_size = 50

    with open(output_file, 'w') as outfile:
        async with httpx.AsyncClient() as client:
            try:
                status = await client.get(f"{SPAN_COLLECTOR_URL}/status", timeout=5.0)
                print(f"Span collector状态: {status.json()}")
            except Exception as e:
                print(f"错误: 无法连接到服务。请先运行 docker-compose up")
                print(f"详情: {e}")
                return

            # 清空已有spans
            await collect_spans(client)

            # 故障模式: 启用故障
            if fault_name:
                clear_all_faults()
                enable_fault(fault_name)

            print("  开始生成请求...")

            try:
                while session_count < target_requests:
                    tasks = [do_user_session(client) for _ in range(batch_size)]
                    results = await asyncio.gather(*tasks)
                    success_count = sum(1 for r in results if r)
                    session_count += success_count

                    # 收集spans
                    await asyncio.sleep(1)
                    spans = await collect_spans(client)

                    # 直接写入 spans，只附加故障类型标签
                    for span in spans:
                        if fault_name:
                            span['fault_type'] = fault_name
                        outfile.write(json.dumps(span, ensure_ascii=False) + '\n')
                        total_span_count += 1

                    progress_pct = (session_count / target_requests) * 100
                    print(f"\r  进度: {session_count}/{target_requests} ({progress_pct:.1f}%) - "
                          f"已写入 {total_span_count} spans", end="", flush=True)

                    await asyncio.sleep(0.05)

            finally:
                if fault_name:
                    disable_fault(fault_name)

            print("\n  收集剩余spans...")
            await asyncio.sleep(16)
            final_spans = await collect_spans(client)

            # 同样直接写入剩余的 spans
            for span in final_spans:
                if fault_name:
                    span['fault_type'] = fault_name
                outfile.write(json.dumps(span, ensure_ascii=False) + '\n')
                total_span_count += 1

    print(f"\n  完成! 共 {total_span_count} spans -> {output_file}")
    return session_count, total_span_count


async def main():
    parser = argparse.ArgumentParser(
        description="Online Boutique 数据生成器",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "targets", nargs="*", default=["all"],
        help="要生成的数据类型，可选:\n"
             "  all      - 生成全部(正常+所有故障)\n"
             "  normal   - 仅正常流量\n"
             "  fault_a  - 货币转换5%%偏差\n"
             "  fault_b  - 邮编归零\n"
             "  fault_c  - 运费+$2\n"
             "  fault_d  - 购物车随机丢商品\n"
             "  fault_e  - 总价不含运费\n"
             "可组合: python generate_normal_data.py normal fault_a fault_c",
    )
    args = parser.parse_args()

    # 展开 "all"
    if "all" in args.targets:
        targets = ALL_TARGETS
    else:
        for t in args.targets:
            if t not in ALL_TARGETS:
                parser.error(f"未知目标: {t}，可选: all, {', '.join(ALL_TARGETS)}")
        targets = args.targets

    print("=" * 60)
    print("Online Boutique 数据生成器")
    print(f"  目标: {', '.join(targets)}")
    print("=" * 60)

    if "normal" in targets:
        print(f"\n[正常流量] 目标会话数: {NORMAL_TARGET_REQUESTS}")
        await generate_data(
            output_file="ob_normal_traffic_v2.jsonl",
            target_requests=NORMAL_TARGET_REQUESTS,
        )

    for fault_name in [t for t in targets if t != "normal"]:
        output_file = FAULT_FILE_MAP[fault_name]
        print(f"\n{'='*60}")
        print(f"[故障流量] {fault_name}: {FAULT_DESCRIPTIONS[fault_name]}")
        print(f"目标会话数: {FAULT_TARGET_REQUESTS}")
        print(f"{'='*60}")
        await generate_data(
            output_file=output_file,
            target_requests=FAULT_TARGET_REQUESTS,
            fault_name=fault_name,
        )

    clear_all_faults()
    print("\n全部完成!")


if __name__ == "__main__":
    asyncio.run(main())
