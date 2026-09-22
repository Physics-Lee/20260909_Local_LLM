#!/bin/bash
curl -s --max-time 580 http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "/home/ubuntu/models/qwen3-8b-awq",
  "messages": [{"role": "user", "content": "如何证明巴塞尔问题？请给出完整证明。"}],
  "max_tokens": 4096,
  "chat_template_kwargs": {"enable_thinking": false}
}' > /home/ubuntu/basel_reply.json
python3 -c "
import json
d = json.load(open('/home/ubuntu/basel_reply.json'))
print(d['choices'][0]['message']['content'])
print('===TOKENS===', d['usage']['completion_tokens'])
"
