#!/bin/bash
curl -s --max-time 580 http://localhost:8001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "巴塞尔问题和黎曼猜想有什么关系？请详细说明。"}],
  "max_tokens": 8000,
  "chat_template_kwargs": {"enable_thinking": false}
}' > /home/ubuntu/riemann_reply.json
python3 -c "
import json
d = json.load(open('/home/ubuntu/riemann_reply.json'))
m = d['choices'][0]['message']
print(m.get('content') or '(empty)')
print('===TOKENS===', d['usage']['completion_tokens'], 'finish:', d['choices'][0]['finish_reason'])
"
