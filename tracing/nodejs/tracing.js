const { v4: uuidv4 } = require('uuid');
const express = require('express');

let serviceName = '';
const spanBuffer = [];

function init(svcName) {
    serviceName = svcName;
}

function getTraceId(metadata) {
    const vals = metadata.get('x-trace-id');
    return vals && vals.length > 0 ? vals[0] : uuidv4();
}

function getParentSpanId(metadata) {
    const vals = metadata.get('x-parent-span-id');
    return vals && vals.length > 0 ? vals[0] : null;
}

function addSpan(span) {
    spanBuffer.push(span);
}

function flushSpans() {
    const spans = [...spanBuffer];
    spanBuffer.length = 0;
    return spans;
}

module.exports = {
    init,
    serviceName: () => serviceName,
    getTraceId,
    getParentSpanId,
    addSpan,
    flushSpans,
    spanBuffer
};
