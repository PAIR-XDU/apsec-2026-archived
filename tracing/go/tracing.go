package jts

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/google/uuid"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

const (
	TraceIDKey      = "x-trace-id"
	ParentSpanIDKey = "x-parent-span-id"
)

type Span struct {
	SpanID    string      `json:"span_id"`
	ParentID  string      `json:"parent_id,omitempty"`
	TraceID   string      `json:"trace_id"`
	Operation string      `json:"operation"`
	StartTime int64       `json:"start_time"`
	EndTime   int64       `json:"end_time"`
	UM        string      `json:"um,omitempty"`
	DM        string      `json:"dm,omitempty"`
	Req       interface{} `json:"req,omitempty"`
	Resp      interface{} `json:"resp,omitempty"`
}

type SpanBuffer struct {
	mu    sync.Mutex
	spans []Span
}

var (
	globalBuffer  = &SpanBuffer{spans: make([]Span, 0)}
	serviceName   string
)

func Init(svcName string) {
	serviceName = svcName
}

func (b *SpanBuffer) Add(span Span) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.spans = append(b.spans, span)
}

func (b *SpanBuffer) Flush() []Span {
	b.mu.Lock()
	defer b.mu.Unlock()
	spans := b.spans
	b.spans = make([]Span, 0)
	return spans
}

func protoToMap(msg interface{}) interface{} {
	if pm, ok := msg.(proto.Message); ok {
		jsonBytes, err := protojson.Marshal(pm)
		if err != nil {
			return fmt.Sprintf("<marshal error: %v>", err)
		}
		var result map[string]interface{}
		if err := json.Unmarshal(jsonBytes, &result); err != nil {
			return string(jsonBytes)
		}
		return result
	}
	return msg
}

func getTraceID(md metadata.MD) string {
	if vals := md.Get(TraceIDKey); len(vals) > 0 {
		return vals[0]
	}
	return uuid.New().String()
}

func getParentSpanID(md metadata.MD) string {
	if vals := md.Get(ParentSpanIDKey); len(vals) > 0 {
		return vals[0]
	}
	return ""
}

// UnaryServerInterceptor 记录入站 gRPC 请求
func UnaryServerInterceptor() grpc.UnaryServerInterceptor {
	return func(ctx context.Context, req interface{}, info *grpc.UnaryServerInfo,
		handler grpc.UnaryHandler) (interface{}, error) {

		md, _ := metadata.FromIncomingContext(ctx)
		traceID := getTraceID(md)
		parentSpanID := getParentSpanID(md)
		spanID := uuid.New().String()

		// 设置新的 context 供下游调用使用
		outMD := metadata.Pairs(TraceIDKey, traceID, ParentSpanIDKey, spanID)
		ctx = metadata.NewOutgoingContext(ctx, outMD)

		startTime := time.Now().UnixNano()
		resp, err := handler(ctx, req)
		endTime := time.Now().UnixNano()

		span := Span{
			SpanID:    spanID,
			ParentID:  parentSpanID,
			TraceID:   traceID,
			Operation: info.FullMethod,
			StartTime: startTime,
			EndTime:   endTime,
			UM:        "", // 入站请求的 UM 由调用方设置
			DM:        serviceName,
			Req:       protoToMap(req),
			Resp:      protoToMap(resp),
		}
		globalBuffer.Add(span)

		return resp, err
	}
}

// UnaryClientInterceptor 记录出站 gRPC 调用
func UnaryClientInterceptor(targetService string) grpc.UnaryClientInterceptor {
	return func(ctx context.Context, method string, req, reply interface{},
		cc *grpc.ClientConn, invoker grpc.UnaryInvoker, opts ...grpc.CallOption) error {

		md, ok := metadata.FromOutgoingContext(ctx)
		if !ok {
			md = metadata.New(nil)
		}

		traceID := ""
		parentSpanID := ""
		if vals := md.Get(TraceIDKey); len(vals) > 0 {
			traceID = vals[0]
		}
		if vals := md.Get(ParentSpanIDKey); len(vals) > 0 {
			parentSpanID = vals[0]
		}

		// 如果没有 trace_id，生成一个新的
		if traceID == "" {
			traceID = uuid.New().String()
		}

		spanID := uuid.New().String()
		md.Set(TraceIDKey, traceID)
		md.Set(ParentSpanIDKey, spanID)
		ctx = metadata.NewOutgoingContext(ctx, md)

		startTime := time.Now().UnixNano()
		err := invoker(ctx, method, req, reply, cc, opts...)
		endTime := time.Now().UnixNano()

		span := Span{
			SpanID:    spanID,
			ParentID:  parentSpanID,
			TraceID:   traceID,
			Operation: method,
			StartTime: startTime,
			EndTime:   endTime,
			UM:        serviceName,
			DM:        targetService,
			Req:       protoToMap(req),
			Resp:      protoToMap(reply),
		}
		globalBuffer.Add(span)

		return err
	}
}

// StartHTTPServer 启动 HTTP 服务器暴露 spans 端点
func StartHTTPServer(port string) {
	http.HandleFunc("/_jts/spans", func(w http.ResponseWriter, r *http.Request) {
		spans := globalBuffer.Flush()
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(spans)
	})

	http.HandleFunc("/_jts/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{
			"service": serviceName,
			"status":  "ok",
		})
	})

	go func() {
		if err := http.ListenAndServe(":"+port, nil); err != nil {
			fmt.Printf("JTS HTTP server error: %v\n", err)
		}
	}()
}
