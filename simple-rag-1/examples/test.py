import ollama
print(ollama.generate(model="llama3", prompt="Say hello")["response"])
