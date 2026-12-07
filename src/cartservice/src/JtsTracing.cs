using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;
using Grpc.Core.Interceptors;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;

namespace JtsTracing
{
    public class Span
    {
        public string span_id { get; set; }
        public string parent_id { get; set; }
        public string trace_id { get; set; }
        public string operation { get; set; }
        public long start_time { get; set; }
        public long end_time { get; set; }
        public string um { get; set; }
        public string dm { get; set; }
        public object req { get; set; }
        public object resp { get; set; }
    }

    public static class SpanBuffer
    {
        private static readonly List<Span> _spans = new();
        private static readonly object _lock = new();
        public static string ServiceName { get; set; }

        public static void Add(Span span)
        {
            lock (_lock)
            {
                _spans.Add(span);
            }
        }

        public static List<Span> Flush()
        {
            lock (_lock)
            {
                var spans = new List<Span>(_spans);
                _spans.Clear();
                return spans;
            }
        }
    }

    public static class FaultCheck
    {
        public static bool IsActive(string name)
        {
            return File.Exists("/tmp/ob-faults/" + name);
        }
    }

    public static class JtsEndpoints
    {
        public static void Map(IEndpointRouteBuilder endpoints)
        {
            endpoints.MapGet("/_jts/spans", async context =>
            {
                var spans = SpanBuffer.Flush();
                var json = JsonSerializer.Serialize(spans);
                context.Response.ContentType = "application/json";
                await context.Response.WriteAsync(json);
            });
            endpoints.MapGet("/_jts/status", async context =>
            {
                context.Response.ContentType = "application/json";
                await context.Response.WriteAsync(
                    $"{{\"service\":\"{SpanBuffer.ServiceName}\",\"status\":\"ok\"}}");
            });
        }
    }

    public class TracingInterceptor : Interceptor
    {
        private static string GetTraceId(Metadata headers)
        {
            var entry = headers.FirstOrDefault(h => h.Key == "x-trace-id");
            return entry?.Value ?? Guid.NewGuid().ToString();
        }

        private static string GetParentSpanId(Metadata headers)
        {
            var entry = headers.FirstOrDefault(h => h.Key == "x-parent-span-id");
            return entry?.Value;
        }

        public override async Task<TResponse> UnaryServerHandler<TRequest, TResponse>(
            TRequest request,
            ServerCallContext context,
            UnaryServerMethod<TRequest, TResponse> continuation)
        {
            var traceId = GetTraceId(context.RequestHeaders);
            var parentSpanId = GetParentSpanId(context.RequestHeaders);
            var spanId = Guid.NewGuid().ToString();

            var startTime = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1_000_000;
            var response = await continuation(request, context);
            var endTime = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1_000_000;

            var span = new Span
            {
                span_id = spanId,
                parent_id = parentSpanId,
                trace_id = traceId,
                operation = context.Method,
                start_time = startTime,
                end_time = endTime,
                um = null,
                dm = SpanBuffer.ServiceName,
                req = request,
                resp = response
            };
            SpanBuffer.Add(span);

            return response;
        }
    }
}
