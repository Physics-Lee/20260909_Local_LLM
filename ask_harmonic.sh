#!/bin/bash
curl -s --max-time 580 http://localhost:8001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "请证明调和级数 1 + 1/2 + 1/3 + 1/4 + ... 是发散的，请给出多种证明方法。"}],
  "max_tokens": 8000,
  "chat_template_kwargs": {"enable_thinking": false}
}' > /home/ubuntu/harmonic_reply.json
python3 -c "
import json
d = json.load(open('/home/ubuntu/harmonic_reply.json'))
m = d['choices'][0]['message']
print(m.get('content') or '(empty)')
print('===TOKENS===', d['usage']['completion_tokens'], 'finish:', d['choices'][0]['finish_reason'])
"
