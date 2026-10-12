#!/bin/bash
curl -s --max-time 580 http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "/home/ubuntu/models/qwen3-14b-awq",
  "messages": [{"role": "user", "content": "如何证明巴塞尔问题？请给出完整证明。"}],
  "max_tokens": 6000
}' > /home/ubuntu/basel14_reply.json
python3 -c "
import json
d = json.load(open('/home/ubuntu/basel14_reply.json'))
print(d['choices'][0]['message']['content'])
print('===TOKENS===', d['usage']['completion_tokens'])
"
