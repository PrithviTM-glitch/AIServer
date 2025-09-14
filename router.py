#!/usr/bin/env python3
"""
AI Server Model Router for Mini PC Setup
Automatically routes queries to the best model based on task type
"""

import requests
import json
import re
from typing import Dict, List, Optional
from dataclasses import dataclass
import logging

@dataclass
class ModelConfig:
    name: str
    specialties: List[str]
    max_context: int
    ram_usage: float  # GB
    priority: int  # Lower = higher priority

class AIServerRouter:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.current_loaded_models = set()
        
        # Define your model configurations - matching your downloaded models
        self.models = {
            "coding": [
                ModelConfig("qwen2.5-coder:14b-instruct", 
                          ["python", "javascript", "java", "cpp", "rust", "go", "sql"], 32768, 9.0, 1),
                ModelConfig("qwen2.5-coder:32b", 
                          ["python", "javascript", "java", "cpp", "rust", "go", "sql", "html", "css"], 32768, 20.0, 2),
            ],
            "reasoning": [
                ModelConfig("qwen2.5-coder:14b-instruct", 
                          ["logic", "math", "analysis", "complex", "algorithms"], 32768, 9.0, 1),
                ModelConfig("qwen2.5-coder:32b-instruct-q4_K_M", 
                          ["logic", "math", "analysis", "complex", "algorithms"], 32768, 20.0, 2)
            ],
            "general": [
                ModelConfig("mistral-nemo:12b", 
                          ["grammar", "writing", "general"], 128000, 7.0, 1),
                ModelConfig("qwen2.5-coder:14b-instruct", 
                          ["grammar", "writing", "general", "multilingual"], 32768, 9.0, 2),
            ]
        }
        
        self.setup_logging()
    
    def setup_logging(self):
        logging.basicConfig(level=logging.INFO, 
                          format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def _messages_to_prompt(self, messages: List[Dict]) -> str:
        """Convert messages format to a single prompt string"""
        if not messages:
            return ""
        
        # If there's only one message, return its content
        if len(messages) == 1:
            return messages[0].get('content', '')
        
        # For multiple messages, format them with role indicators
        prompt_parts = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if role == 'system':
                prompt_parts.append(f"System: {content}")
            elif role == 'assistant':
                prompt_parts.append(f"Assistant: {content}")
            else:  # user or any other role
                prompt_parts.append(f"User: {content}")
        
        return "\n\n".join(prompt_parts)
    
    def detect_task_type(self, prompt: str) -> str:
        """Detect the type of task based on prompt content"""
        prompt_lower = prompt.lower()
        
        # Coding indicators
        code_indicators = [
            'write code', 'function', 'class', 'algorithm', 'debug', 'python', 
            'javascript', 'java', 'cpp', 'rust', 'go', 'sql', 'html', 'css',
            'def ', 'import ', 'function(', 'console.log', '#include'
        ]
        
        # Reasoning indicators  
        reasoning_indicators = [
            'analyze', 'explain why', 'logical', 'reasoning', 'prove', 'solve',
            'calculate', 'math', 'logic', 'deduce', 'infer', 'conclude'
        ]
        
        # Check for code patterns
        if any(indicator in prompt_lower for indicator in code_indicators):
            return "coding"
        elif any(indicator in prompt_lower for indicator in reasoning_indicators):
            return "reasoning"
        else:
            return "general"
    
    def select_best_model(self, task_type: str, context_length: int = 2048) -> Optional[ModelConfig]:
        """Select the best available model for the task"""
        available_models = self.models.get(task_type, self.models["general"])
        
        # Debug output
        self.logger.info(f"Task type: {task_type}")
        self.logger.info(f"Available models: {[m.name for m in available_models]}")
        
        # Filter by context length and sort by priority
        suitable_models = [
            model for model in available_models 
            if model.max_context >= context_length
        ]
        
        if not suitable_models:
            return None
        
        selected = min(suitable_models, key=lambda x: x.priority)
        self.logger.info(f"Selected model: {selected.name} (priority: {selected.priority})")
        return selected
    
    def ensure_model_loaded(self, model_name: str) -> bool:
        """Ensure model is loaded and ready"""
        try:
            # Check if model is already loaded
            response = requests.post(f"{self.base_url}/api/generate", 
                                   json={"model": model_name, "prompt": "test", "stream": False},
                                   timeout=5)
            
            if response.status_code == 200:
                self.current_loaded_models.add(model_name)
                return True
        except:
            pass
        
        # Try to load the model
        self.logger.info(f"Loading model: {model_name}")
        try:
            response = requests.post(f"{self.base_url}/api/pull", 
                                   json={"name": model_name})
            if response.status_code == 200:
                self.current_loaded_models.add(model_name)
                return True
        except Exception as e:
            self.logger.error(f"Failed to load model {model_name}: {e}")
            
        return False
    
    def query(self, messages: List[Dict], model_override: Optional[str] = None, max_tokens: int = 2048, stream: bool = False):
        """
        Main query method with automatic model selection or manual override
        
        Args:
            messages: List of message objects with 'role' and 'content' keys
            model_override: Optional specific model name to use (bypasses automatic selection)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            Dict containing response, model used, task type, and timing info
            Or generator for streaming responses
        """
        # Convert messages to a single prompt for task detection and processing
        prompt = self._messages_to_prompt(messages)
        
        if model_override:
            selected_model = model_override
            task_type = "override"
            self.logger.info(f"Using manually specified model: {model_override}")
        else:
            task_type = self.detect_task_type(prompt)
            model_config = self.select_best_model(task_type, len(prompt))
            
            if not model_config:
                return {"error": "No suitable model found"}
                
            selected_model = model_config.name
        
        # Ensure model is loaded
        if not self.ensure_model_loaded(selected_model):
            return {"error": f"Failed to load model: {selected_model}"}
        
        self.logger.info(f"Using model: {selected_model} for task: {task_type}")
        
        try:
            request_data = {
                "model": selected_model,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "num_ctx": 8192,
                    "num_thread": 16,
                    "batch_size": 512,
                    "num_gpu": 0
                }
            }
            
            if stream:
                # Return generator for streaming responses
                return self._stream_response(request_data, selected_model, task_type)
            else:
                response = requests.post(f"{self.base_url}/api/generate", 
                                       json=request_data,
                                       timeout=600)  # 10 minute timeout
                
                if response.status_code == 200:
                    result = response.json()
                    return {
                        "response": result.get("response", ""),
                        "model": selected_model,
                        "task_type": task_type,
                        "total_duration": result.get("total_duration", 0),
                        "load_duration": result.get("load_duration", 0)
                    }
                else:
                    return {"error": f"API request failed: {response.status_code}"}
                
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {"error": str(e)}
    
    def _stream_response(self, request_data: Dict, selected_model: str, task_type: str):
        """Generator for streaming responses"""
        try:
            response = requests.post(f"{self.base_url}/api/generate", 
                                   json=request_data,
                                   stream=True,
                                   timeout=600)
            
            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        try:
                            chunk = json.loads(line.decode('utf-8'))
                            yield {
                                "response": chunk.get("response", ""),
                                "model": selected_model,
                                "task_type": task_type,
                                "done": chunk.get("done", False),
                                "total_duration": chunk.get("total_duration", 0),
                                "load_duration": chunk.get("load_duration", 0)
                            }
                        except json.JSONDecodeError:
                            continue
            else:
                yield {"error": f"API request failed: {response.status_code}"}
                
        except Exception as e:
            self.logger.error(f"Streaming failed: {e}")
            yield {"error": str(e)}
    
    def get_status(self) -> Dict:
        """Get server status and loaded models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                return {
                    "available_models": [model["name"] for model in models],
                    "loaded_models": list(self.current_loaded_models),
                    "server_status": "online"
                }
        except:
            return {"server_status": "offline"}

# Example usage and API server
if __name__ == "__main__":
    from flask import Flask, request, jsonify, Response
    from flask_cors import CORS
    
    app = Flask(__name__)
    CORS(app)  # Enable CORS for web access
    
    router = AIServerRouter()
    
    @app.route('/api/chat', methods=['POST'])
    def chat():
        """
        Chat endpoint - supports automatic model selection or manual override
        
        Request JSON format:
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "Your question or task"}
            ],
            "model": "optional-model-name",  # Override automatic selection
            "max_tokens": 2048,  # Optional, default 2048
            "stream": false  # Optional, default false
        }
        
        Backward compatibility: also accepts "prompt" field
        """
        data = request.json
        
        # Handle both new messages format and legacy prompt format
        messages = data.get('messages')
        if not messages:
            # Backward compatibility with prompt field
            prompt = data.get('prompt', '')
            if not prompt:
                return jsonify({"error": "No messages or prompt provided"}), 400
            messages = [{"role": "user", "content": prompt}]
        
        model = data.get('model')  # Optional model override
        max_tokens = data.get('max_tokens', 2048)
        stream = data.get('stream', False)
        
        if not messages or not isinstance(messages, list):
            return jsonify({"error": "Messages must be a non-empty list"}), 400
        
        result = router.query(messages, model, max_tokens, stream)
        
        if stream and hasattr(result, '__iter__'):
            # Handle streaming response

            
            def generate():
                for chunk in result:
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            
            return Response(generate(), mimetype='text/plain')
        else:
            return jsonify(result)
    
    @app.route('/api/status', methods=['GET'])
    def status():
        return jsonify(router.get_status())
    
    @app.route('/api/models', methods=['GET'])
    def list_models():
        all_models = []
        for category, models in router.models.items():
            for model in models:
                all_models.append({
                    "name": model.name,
                    "category": category,
                    "specialties": model.specialties,
                    "ram_usage": model.ram_usage,
                    "max_context": model.max_context
                })
        return jsonify({"models": all_models})
    
    print("AI Server Router starting on http://0.0.0.0:5000")
    print("Endpoints:")
    print("  POST /api/chat - Send queries (supports messages format and streaming)")
    print("  GET /api/status - Server status")
    print("  GET /api/models - List available models")
    print("")
    print("Example requests:")
    print('  Messages format: {"messages": [{"role": "user", "content": "Hello"}], "stream": false}')
    print('  Legacy format: {"prompt": "Hello", "stream": false}')
    
    app.run(host='0.0.0.0', port=5000, debug=False)