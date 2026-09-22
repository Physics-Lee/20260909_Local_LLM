#!/bin/bash
curl -s --max-time 580 http://localhost:8001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "如何证明巴塞尔问题？请给出完整证明。"}],
  "max_tokens": 8000,
  "chat_template_kwargs": {"enable_thinking": false}
}' > /home/ubuntu/basel38_reply.json
python3 -c "
import json
d = json.load(open('/home/ubuntu/basel38_reply.json'))
m = d['choices'][0]['message']
print('---REASONING(tail 200)---')
print((m.get('reasoning_content') or '')[-200:])
print('---CONTENT---')
print(m.get('content') or '(empty)')
print('===TOKENS===', d['usage']['completion_tokens'], 'finish:', d['choices'][0]['finish_reason'])
"
