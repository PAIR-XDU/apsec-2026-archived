import uuid
import time
import json
import threading
from flask import Flask, jsonify

service_name = ''
span_buffer = []
buffer_lock = threading.Lock()

def init(svc_name):
    global service_name
    service_name = svc_name

def add_span(span):
    with buffer_lock:
        span_buffer.append(span)

def flush_spans():
    with buffer_lock:
        spans = span_buffer.copy()
        span_buffer.clear()
        return spans

def get_trace_id(context):
    """从 gRPC context 获取 trace_id"""
    for key, value in context.invocation_metadata():
        if key == 'x-trace-id':
            return value
    return str(uuid.uuid4())

def get_parent_span_id(context):
    """从 gRPC context 获取 parent_span_id"""
    for key, value in context.invocation_metadata():
        if key == 'x-parent-span-id':
            return value
    return None

def start_http_server(port):
    """启动 HTTP 服务器暴露 spans 端点"""
    app = Flask(__name__)

    @app.route('/_jts/spans', methods=['GET'])
    def get_spans():
        spans = flush_spans()
        return jsonify(spans)

    @app.route('/_jts/status', methods=['GET'])
    def get_status():
        return jsonify({
            'service': service_name,
            'status': 'ok'
        })

    def run():
        app.run(host='0.0.0.0', port=port, threaded=True)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
