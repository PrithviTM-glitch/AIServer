#!/usr/bin/env python3
"""
Test script for the updated AI Server Router API
Demonstrates the new messages format and streaming capabilities
"""

import requests
import json
import time

def test_messages_api():
    """Test the new messages format API"""
    url = "http://localhost:5000/api/chat"
    
    # Test 1: Simple user message
    print("=== Test 1: Simple User Message ===")
    data = {
        "messages": [
            {"role": "user", "content": "Write a simple Python function to add two numbers"}
        ],
        "stream": False,
        "max_tokens": 100
    }
    
    response = requests.post(url, json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"Model used: {result.get('model', 'unknown')}")
        print(f"Task type: {result.get('task_type', 'unknown')}")
        print(f"Response: {result.get('response', 'No response')[:200]}...")
    else:
        print(f"Error: {response.status_code} - {response.text}")
    
    print("\n" + "="*60 + "\n")
    
    # Test 2: System message with user message
    print("=== Test 2: System + User Messages ===")
    data = {
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant. Be concise."},
            {"role": "user", "content": "Explain what a Python dictionary is in one sentence."}
        ],
        "stream": False
    }
    
    response = requests.post(url, json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"Model used: {result.get('model', 'unknown')}")
        print(f"Response: {result.get('response', 'No response')}")
    else:
        print(f"Error: {response.status_code} - {response.text}")
    
    print("\n" + "="*60 + "\n")

def test_streaming_api():
    """Test the streaming functionality"""
    print("=== Test 3: Streaming Response ===")
    url = "http://localhost:5000/api/chat"
    
    data = {
        "messages": [
            {"role": "user", "content": "Count from 1 to 5 and explain each number"}
        ],
        "stream": True,
        "max_tokens": 150
    }
    
    try:
        response = requests.post(url, json=data, stream=True)
        if response.status_code == 200:
            print("Streaming response:")
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        data_str = line_str[6:]  # Remove 'data: ' prefix
                        if data_str != '[DONE]':
                            try:
                                chunk = json.loads(data_str)
                                if chunk.get('response'):
                                    print(chunk['response'], end='', flush=True)
                            except json.JSONDecodeError:
                                continue
                        else:
                            print("\n[Stream complete]")
                            break
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Streaming error: {e}")
    
    print("\n" + "="*60 + "\n")

def test_backward_compatibility():
    """Test backward compatibility with the old prompt format"""
    print("=== Test 4: Backward Compatibility (Prompt Format) ===")
    url = "http://localhost:5000/api/chat"
    
    data = {
        "prompt": "What is machine learning?",
        "stream": False,
        "max_tokens": 100
    }
    
    response = requests.post(url, json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"Model used: {result.get('model', 'unknown')}")
        print(f"Response: {result.get('response', 'No response')[:200]}...")
    else:
        print(f"Error: {response.status_code} - {response.text}")
    
    print("\n" + "="*60 + "\n")

def test_model_override():
    """Test manual model selection"""
    print("=== Test 5: Model Override ===")
    url = "http://localhost:5000/api/chat"
    
    data = {
        "messages": [
            {"role": "user", "content": "Write a hello world program"}
        ],
        "model": "mistral-nemo:12b",  # Force specific model
        "stream": False
    }
    
    response = requests.post(url, json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"Requested model: mistral-nemo:12b")
        print(f"Actual model used: {result.get('model', 'unknown')}")
        print(f"Response: {result.get('response', 'No response')[:200]}...")
    else:
        print(f"Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    print("Testing AI Server Router with new API features")
    print("Make sure the server is running on http://localhost:5000")
    print("="*60)
    
    try:
        # Test basic connectivity
        response = requests.get("http://localhost:5000/api/status", timeout=5)
        if response.status_code == 200:
            print("✓ Server is reachable")
        else:
            print("✗ Server returned error:", response.status_code)
            exit(1)
    except requests.exceptions.RequestException as e:
        print(f"✗ Cannot connect to server: {e}")
        print("Please start the server first: python router.py")
        exit(1)
    
    print()
    
    # Run tests
    test_messages_api()
    test_streaming_api()
    test_backward_compatibility()
    test_model_override()
    
    print("All tests completed!")