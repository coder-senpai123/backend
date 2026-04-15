import os
from mistralai.client import Mistral

client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))

inputs = [{"role": "user", "content": "Return the JSON: {\"test\":\"ok\"}"}]
completion_args = {"temperature": 0.0, "max_tokens": 100, "top_p": 1}

try:
    response = client.beta.conversations.start(
        inputs=inputs,
        model="mistral-large-2512",
        instructions="",
        completion_args=completion_args,
        tools=[],
    )
    import json
    # Print the structure of the response to see how to extract the content
    print("TYPE:", type(response))
    if hasattr(response, "model_dump_json"):
        print("DUMP:", response.model_dump_json())
    else:
        print("DIR:", dir(response))
        print("DICT:", getattr(response, "__dict__", {}))
except Exception as e:
    print("ERROR:", e)
