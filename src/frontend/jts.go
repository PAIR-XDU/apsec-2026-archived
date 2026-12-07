package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"sync"
	"time"

	"github.com/google/uuid"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

// ===== JTS Tracing =====

const (
	jtsTraceIDKey      = "x-trace-id"
	jtsParentSpanIDKey = "x-parent-span-id"
)

type jtsSpan struct {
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

var (
	jtsSpans    []jtsSpan
	jtsMu       sync.Mutex
	jtsSvcName  string
)

func jtsInit(svcName string) {
	jtsSvcName = svcName
}

func jtsAdd(s jtsSpan) {
	jtsMu.Lock()
	defer jtsMu.Unlock()
	jtsSpans = append(jtsSpans, s)
}

func jtsFlush() []jtsSpan {
	jtsMu.Lock()
	defer jtsMu.Unlock()
	out := jtsSpans
	jtsSpans = nil
	if out == nil {
		return []jtsSpan{}
	}
	return out
}

func jtsProtoToMap(msg interface{}) interface{} {
	if pm, ok := msg.(proto.Message); ok {
		b, err := protojson.Marshal(pm)
		if err != nil {
			return nil
		}
		var m map[string]interface{}
		json.Unmarshal(b, &m)
		return m
	}
	return msg
}

func jtsGetTraceID(md metadata.MD) string {
	if v := md.Get(jtsTraceIDKey); len(v) > 0 {
		return v[0]
	}
	return uuid.New().String()
}

func jtsGetParentSpanID(md metadata.MD) string {
	if v := md.Get(jtsParentSpanIDKey); len(v) > 0 {
		return v[0]
	}
	return ""
}

// jtsServerInterceptor records inbound gRPC calls
func jtsServerInterceptor() grpc.UnaryServerInterceptor {
	return func(ctx context.Context, req interface{},
		info *grpc.UnaryServerInfo,
		handler grpc.UnaryHandler) (interface{}, error) {

		md, _ := metadata.FromIncomingContext(ctx)
		traceID := jtsGetTraceID(md)
		parentSpanID := jtsGetParentSpanID(md)
		spanID := uuid.New().String()

		// propagate to downstream calls
		outMD := metadata.Pairs(
			jtsTraceIDKey, traceID,
			jtsParentSpanIDKey, spanID,
		)
		ctx = metadata.NewOutgoingContext(ctx, outMD)

		start := time.Now().UnixNano()
		resp, err := handler(ctx, req)
		end := time.Now().UnixNano()

		jtsAdd(jtsSpan{
			SpanID:    spanID,
			ParentID:  parentSpanID,
			TraceID:   traceID,
			Operation: info.FullMethod,
			StartTime: start,
			EndTime:   end,
			DM:        jtsSvcName,
			Req:       jtsProtoToMap(req),
			Resp:      jtsProtoToMap(resp),
		})
		return resp, err
	}
}

// jtsClientInterceptor records outbound gRPC calls
func jtsClientInterceptor(target string) grpc.UnaryClientInterceptor {
	return func(ctx context.Context, method string,
		req, reply interface{},
		cc *grpc.ClientConn,
		invoker grpc.UnaryInvoker,
		opts ...grpc.CallOption) error {

		md, ok := metadata.FromOutgoingContext(ctx)
		if !ok {
			md = metadata.New(nil)
		}
		traceID := ""
		parentSpanID := ""
		if v := md.Get(jtsTraceIDKey); len(v) > 0 {
			traceID = v[0]
		}
		if v := md.Get(jtsParentSpanIDKey); len(v) > 0 {
			parentSpanID = v[0]
		}

		// 如果没有 trace_id，生成一个新的
		if traceID == "" {
			traceID = uuid.New().String()
		}

		spanID := uuid.New().String()
		md.Set(jtsTraceIDKey, traceID)
		md.Set(jtsParentSpanIDKey, spanID)
		ctx = metadata.NewOutgoingContext(ctx, md)

		start := time.Now().UnixNano()
		err := invoker(ctx, method, req, reply, cc, opts...)
		end := time.Now().UnixNano()

		jtsAdd(jtsSpan{
			SpanID:    spanID,
			ParentID:  parentSpanID,
			TraceID:   traceID,
			Operation: method,
			StartTime: start,
			EndTime:   end,
			UM:        jtsSvcName,
			DM:        target,
			Req:       jtsProtoToMap(req),
			Resp:      jtsProtoToMap(reply),
		})
		return err
	}
}

// jtsStartHTTP starts the JTS spans HTTP endpoint
func jtsStartHTTP(port string) {
	mux := http.NewServeMux()
	mux.HandleFunc("/_jts/spans", func(w http.ResponseWriter, r *http.Request) {
		spans := jtsFlush()
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(spans)
	})
	mux.HandleFunc("/_jts/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"service":"%s","status":"ok"}`, jtsSvcName)
	})
	go http.ListenAndServe(":"+port, mux)
}

// jtsCheckFault checks if a fault flag file exists
func jtsCheckFault(name string) bool {
	_, err := os.Stat("/tmp/ob-faults/" + name)
	return err == nil
}
