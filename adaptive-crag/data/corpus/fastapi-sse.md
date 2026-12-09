# FastAPI 异步服务与 SSE

## Blocking work in an async route

Async routes share an event loop. A blocking filesystem call can stall every coroutine served by that worker. Wrap a small synchronous I/O call with `asyncio.to_thread` and await the result. Use a process or worker service for sustained CPU-bound processing.

```python
@app.get("/notes/{name}")
async def get_note(name: str):
    text = await asyncio.to_thread(read_local_note, name)
    return {"text": text}
```

| Workload | Placement |
| --- | --- |
| Synchronous filesystem I/O | Thread |
| Large CPU-bound transform | Process worker |

## Wire format for server-sent events

浏览器的 `EventSource` 读取 `text/event-stream`。SSE 可以用 `event:` 区分事件类型，用 `data:` 携带单行 JSON。每条消息必须用一个空行结束。FastAPI 的 `StreamingResponse` 可以逐条输出这些消息。

```python
def encode(event: str, payload: dict) -> str:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"
```

| 字段 | 示例用途 |
| --- | --- |
| event | 区分 progress 和 done |
| data | 携带事件载荷 |
| id | 应用自行实现重连后的恢复位置 |

## Streaming through a reverse proxy

If SSE arrives in a burst, compare the direct app connection with the proxied connection using `curl -N`. For an Nginx route, turn off `proxy_buffering` and set the idle timeout above the heartbeat interval. An SSE comment such as `: ping` keeps the stream active without delivering a message to the handler.

```nginx
location /events/ {
    proxy_pass http://notes_backend;
    proxy_buffering off;
    proxy_read_timeout 60s;
}
```

| Symptom | Check |
| --- | --- |
| Direct stream works, proxy bursts | Response buffering |
| Drops at a fixed idle interval | Timeout and heartbeat |

## Browser cancellation and cleanup

客户端断开后，流生成器应释放订阅和上游连接。在等待新的事件前检查 `request.is_disconnected()`，用 `finally` 收尾，也能覆盖生成器在 await 期间被取消的情况。关闭操作应能安全执行一次。

```python
async def stream(request, subscription):
    try:
        while not await request.is_disconnected():
            yield await subscription.next_event()
    finally:
        await subscription.aclose()
```

| 结束原因 | 清理 |
| --- | --- |
| 正常结束 | 关闭订阅 |
| 浏览器断开 | 关闭上游流 |
