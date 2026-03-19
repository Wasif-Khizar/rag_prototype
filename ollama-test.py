from ollama import chat

response = chat(
    model='qwen3.5:0.8b',
    messages=[{'role': 'user', 'content': 'what is porn?'}],
)
print(response.message.content)