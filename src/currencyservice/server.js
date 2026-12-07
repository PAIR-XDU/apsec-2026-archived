/*
 * Copyright 2018 Google LLC.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

const pino = require('pino');
const logger = pino({
  name: 'currencyservice-server',
  messageKey: 'message',
  formatters: {
    level (logLevelString, logLevelNum) {
      return { severity: logLevelString }
    }
  }
});

if(process.env.DISABLE_PROFILER) {
  logger.info("Profiler disabled.")
}
else {
  logger.info("Profiler enabled.")
  require('@google-cloud/profiler').start({
    serviceContext: {
      service: 'currencyservice',
      version: '1.0.0'
    }
  });
}

// Register GRPC OTel Instrumentation for trace propagation
// regardless of whether tracing is emitted.
const { GrpcInstrumentation } = require('@opentelemetry/instrumentation-grpc');
const { registerInstrumentations } = require('@opentelemetry/instrumentation');

registerInstrumentations({
  instrumentations: [new GrpcInstrumentation()]
});

if(process.env.ENABLE_TRACING == "1") {
  logger.info("Tracing enabled.")

  const { resourceFromAttributes } = require('@opentelemetry/resources');

  const { ATTR_SERVICE_NAME } = require('@opentelemetry/semantic-conventions');

  const opentelemetry = require('@opentelemetry/sdk-node');

  const { OTLPTraceExporter } = require('@opentelemetry/exporter-otlp-grpc');

  const collectorUrl = process.env.COLLECTOR_SERVICE_ADDR;
  const traceExporter = new OTLPTraceExporter({url: collectorUrl});
  const sdk = new opentelemetry.NodeSDK({
    resource: resourceFromAttributes({
      [ ATTR_SERVICE_NAME ]: process.env.OTEL_SERVICE_NAME || 'currencyservice',
    }),
    traceExporter: traceExporter,
  });

  sdk.start()
}
else {
  logger.info("Tracing disabled.")
}

const path = require('path');
const grpc = require('@grpc/grpc-js');
const protoLoader = require('@grpc/proto-loader');
const fs = require('fs');
const { v4: uuidv4 } = require('uuid');
const express = require('express');

// ===== JTS Tracing =====
const jtsSpanBuffer = [];
const jtsSvcName = 'currencyservice';

function jtsFlush() {
    const spans = [...jtsSpanBuffer];
    jtsSpanBuffer.length = 0;
    return spans;
}

function jtsCheckFault(name) {
    try { fs.accessSync('/tmp/ob-faults/' + name); return true; }
    catch { return false; }
}

function jtsStartHTTP(port) {
    const app = express();
    app.get('/_jts/spans', (req, res) => res.json(jtsFlush()));
    app.get('/_jts/status', (req, res) => res.json({ service: jtsSvcName, status: 'ok' }));
    app.listen(port, () => logger.info(`JTS HTTP on port ${port}`));
}

jtsStartHTTP(7001);
// ===== End JTS =====

const MAIN_PROTO_PATH = path.join(__dirname, './proto/demo.proto');
const HEALTH_PROTO_PATH = path.join(__dirname, './proto/grpc/health/v1/health.proto');

const PORT = process.env.PORT;

const shopProto = _loadProto(MAIN_PROTO_PATH).hipstershop;
const healthProto = _loadProto(HEALTH_PROTO_PATH).grpc.health.v1;

/**
 * Helper function that loads a protobuf file.
 */
function _loadProto (path) {
  const packageDefinition = protoLoader.loadSync(
    path,
    {
      keepCase: true,
      longs: String,
      enums: String,
      defaults: true,
      oneofs: true
    }
  );
  return grpc.loadPackageDefinition(packageDefinition);
}

/**
 * Helper function that gets currency data from a stored JSON file
 * Uses public data from European Central Bank
 */
function _getCurrencyData (callback) {
  const data = require('./data/currency_conversion.json');
  callback(data);
}

/**
 * Helper function that handles decimal/fractional carrying
 */
function _carry (amount) {
  const fractionSize = Math.pow(10, 9);
  amount.nanos += (amount.units % 1) * fractionSize;
  amount.units = Math.floor(amount.units) + Math.floor(amount.nanos / fractionSize);
  amount.nanos = amount.nanos % fractionSize;
  return amount;
}

/**
 * Lists the supported currencies
 */
function getSupportedCurrencies (call, callback) {
  const startTime = process.hrtime.bigint();
  const md = call.metadata;
  const traceIdArr = md.get('x-trace-id');
  const traceId = (traceIdArr && traceIdArr.length > 0) ? traceIdArr[0] : uuidv4();
  const parentSpanIdArr = md.get('x-parent-span-id');
  const parentSpanId = (parentSpanIdArr && parentSpanIdArr.length > 0) ? parentSpanIdArr[0] : null;
  const spanId = uuidv4();

  logger.info('Getting supported currencies...');
  _getCurrencyData((data) => {
    const resp = {currency_codes: Object.keys(data)};
    const endTime = process.hrtime.bigint();
    jtsSpanBuffer.push({
      span_id: spanId, parent_id: parentSpanId, trace_id: traceId,
      operation: '/hipstershop.CurrencyService/GetSupportedCurrencies',
      start_time: Number(startTime / 1000000n), end_time: Number(endTime / 1000000n),
      dm: jtsSvcName, req: call.request, resp: resp
    });
    callback(null, resp);
  });
}

/**
 * Converts between currencies
 */
function convert (call, callback) {
  const startTime = process.hrtime.bigint();
  const md = call.metadata;
  const traceIdArr = md.get('x-trace-id');
  const traceId = (traceIdArr && traceIdArr.length > 0) ? traceIdArr[0] : uuidv4();
  const parentSpanIdArr = md.get('x-parent-span-id');
  const parentSpanId = (parentSpanIdArr && parentSpanIdArr.length > 0) ? parentSpanIdArr[0] : null;
  const spanId = uuidv4();

  try {
    _getCurrencyData((data) => {
      const request = call.request;

      // Convert: from_currency --> EUR
      const from = request.from;
      const euros = _carry({
        units: from.units / data[from.currency_code],
        nanos: from.nanos / data[from.currency_code]
      });

      euros.nanos = Math.round(euros.nanos);

      // Convert: EUR --> to_currency
      const result = _carry({
        units: euros.units * data[request.to_code],
        nanos: euros.nanos * data[request.to_code]
      });

      result.units = Math.floor(result.units);
      result.nanos = Math.floor(result.nanos);
      result.currency_code = request.to_code;

      // Fault A: 5% currency bias
      if (jtsCheckFault('fault_a')) {
        result.units = Math.floor(result.units * 1.05);
        result.nanos = Math.floor(result.nanos * 1.05);
      }

      logger.info(`conversion request successful`);
      const endTime = process.hrtime.bigint();
      jtsSpanBuffer.push({
        span_id: spanId, parent_id: parentSpanId, trace_id: traceId,
        operation: '/hipstershop.CurrencyService/Convert',
        start_time: Number(startTime / 1000000n),
        end_time: Number(endTime / 1000000n),
        dm: jtsSvcName, req: call.request, resp: result
      });
      callback(null, result);
    });
  } catch (err) {
    logger.error(`conversion request failed: ${err}`);
    callback(err.message);
  }
}

/**
 * Endpoint for health checks
 */
function check (call, callback) {
  callback(null, { status: 'SERVING' });
}

/**
 * Starts an RPC server that receives requests for the
 * CurrencyConverter service at the sample server port
 */
function main () {
  logger.info(`Starting gRPC server on port ${PORT}...`);
  const server = new grpc.Server();
  server.addService(shopProto.CurrencyService.service, {getSupportedCurrencies, convert});
  server.addService(healthProto.Health.service, {check});

  server.bindAsync(
    `[::]:${PORT}`,
    grpc.ServerCredentials.createInsecure(),
    function() {
      logger.info(`CurrencyService gRPC server started on port ${PORT}`);
      server.start();
    },
   );
}

main();
