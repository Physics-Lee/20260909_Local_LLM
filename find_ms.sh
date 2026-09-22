#!/bin/bash
curl -s --max-time 25 "https://modelscope.cn/api/v1/dolphin/datasets?PageSize=10&PageNumber=1&Query=CMATH" | head -c 1500
echo
echo ===
curl -s --max-time 25 "https://modelscope.cn/api/v1/dolphin/datasets?PageSize=10&PageNumber=1&Query=math23k" | head -c 800
