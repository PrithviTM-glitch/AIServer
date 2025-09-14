import requests
import time
import json

def test_model_speed(model, prompt):
    start_time = time.time()
    try:
        response = requests.post("http://localhost:11434/api/generate", 
                               json={
                                   "model": model,
                                   "prompt": prompt,
                                   "stream": False,
                                   "options": {
                                       "num_predict": 100,  # Shorter response for testing
                                       "num_ctx": 2048,     # Smaller context
                                       "temperature": 0.7,
                                       "num_thread": 12
                                   }
                               }, 
                               timeout=60)
        end_time = time.time()
        
        if response.status_code == 200:
            result = response.json()
            print(f"Model: {model}")
            print(f"Time: {end_time - start_time:.2f} seconds")
            print(f"Response: {result['response'][:100]}...")
            print("-" * 50)
            return True
        else:
            print(f"Error with {model}: {response.status_code}")
            return False
    except Exception as e:
        print(f"Timeout/Error with {model}: {e}")
        return False

# Test each model
models_to_test = [
    "mistral-nemo:12b",
    "qwen2.5-coder:14b-instruct",
    "llama3.1:70b-instruct-q4_K_M",
    "qwen2.5-coder:32b-instruct-q4_K_M"

]

for model in models_to_test:
    test_model_speed(model, "Write a Python hello world function")
    time.sleep(5)  # Brief pause between tests