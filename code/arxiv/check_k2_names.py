from modelscope.hub.api import HubApi
api = HubApi()
names = ["K2-Horizon-7B", "k2/K2-Horizon-7B", "K2/K2-Horizon-7B",
         "K2-Horizon/K2-Horizon-7B", "AI-ModelScope/K2-Horizon-7B",
         "K2-Horizon-7B-AWQ", "K2-Horizon-7B-GPTQ-Int4",
         "kimi/K2-Horizon-7B", "moonshot/K2-Horizon-7B"]
for name in names:
    try:
        api.get_model(name)
        print("EXISTS:", name)
    except Exception as e:
        print("NO:", name, str(e)[:60])
