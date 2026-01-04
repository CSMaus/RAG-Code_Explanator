#!/usr/bin/env python3
import os
import requests
from typing import List, Dict, Tuple
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import HumanMessage, AIMessage
from rag import RAGSystem

class ChatEngine:
    def __init__(self):
        self.rag = RAGSystem()
        self.messages = []
        self.max_messages = 40
        self.ollama_url = "http://localhost:11434"
        self.model = "qwen2.5:7b-instruct"
    
    def index_codebase(self, directory_path: str, use_ollama_embeddings: bool = False) -> str:
        try:
            suffix = "_ollama" if use_ollama_embeddings else "_tfidf"
            index_path = f"{directory_path}/.paut_index{suffix}"
            
            if os.path.exists(f"{index_path}/store.pkl"):
                self.rag = RAGSystem(use_ollama_embeddings)
                self.rag.load_index(index_path)
                embed_type = "Ollama" if use_ollama_embeddings else "TF-IDF"
                return f"Loaded existing {embed_type} embeddings from cache"
            
            self.rag = RAGSystem(use_ollama_embeddings)
            result = self.rag.ingest_directory(directory_path)
            self.rag.save_index(index_path)
            embed_type = "Ollama" if use_ollama_embeddings else "TF-IDF"
            return f"Created {embed_type} embeddings: {result['files_processed']} files, {result['chunks_created']} chunks"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, message: str) -> str:
        if not message.strip():
            return ""
        
        context_chunks = self.rag.retrieve(message, k=3)
        context = self._build_context(context_chunks)
        
        chat_history = self._get_chat_history()
        
        korean_chars = any('\uac00' <= char <= '\ud7af' for char in message)
        
        if korean_chars:
            system_prompt = """당신은 코드베이스 분석을 도와주는 전문 AI 어시스턴트입니다. 

중요한 규칙:
- 반드시 한국어로만 답변하세요
- 절대로 중국어, 일본어, 영어나 다른 언어를 사용하지 마세요
- 제공된 코드 컨텍스트와 대화 기록을 바탕으로 정확하고 상세한 답변을 제공하세요
- 코드 예시가 필요한 경우 관련 부분을 인용하여 설명하세요
- 모르는 내용은 솔직히 "모르겠습니다"라고 답변하세요

당신의 역할: 코드 분석, 함수 설명, 클래스 구조 파악, 버그 찾기, 개선 제안 등을 도와주는 것입니다."""
        else:
            system_prompt = """You are a professional AI assistant specialized in codebase analysis and software development.

Important rules:
- Answer ONLY in English, never use Korean, Chinese, Japanese or any other language
- Provide accurate and detailed responses based on the provided code context and conversation history
- When explaining code, quote relevant sections and provide clear explanations
- If you don't know something, honestly say "I don't know"
- Focus on being helpful for code analysis, function explanations, class structure understanding, bug finding, and improvement suggestions

Your role: Help with code analysis, explain functions, understand class structures, find bugs, suggest improvements, and answer technical questions about the codebase."""
        
        prompt = f"""System: {system_prompt}

Context:
{context}

Previous conversation:
{chat_history}

User: {message}
Assistant:"""
        
        response = self._call_ollama(prompt)
        
        self.messages.append(HumanMessage(content=message))
        self.messages.append(AIMessage(content=response))
        
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        
        return response
    
    def _build_context(self, chunks: List[Dict]) -> str:
        if not chunks:
            return "No relevant context found"
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            file_info = chunk['file_name']
            
            elements = []
            if chunk.get('classes'):
                elements.extend([f"class {c}" for c in chunk['classes']])
            if chunk.get('methods'):
                elements.extend([f"method {m}" for m in chunk['methods']])
            if chunk.get('functions'):
                elements.extend([f"function {f}" for f in chunk['functions']])
            if chunk.get('properties'):
                elements.extend([f"property {p}" for p in chunk['properties']])
            
            if elements:
                file_info += f" ({', '.join(elements[:3])})"
            
            content = chunk['content'][:400] + "..." if len(chunk['content']) > 400 else chunk['content']
            context_parts.append(f"[{i}] {file_info}:\n{content}")
        
        return "\n\n".join(context_parts)
    
    def _get_chat_history(self) -> str:
        if not self.messages:
            return ""
        
        history_parts = []
        for msg in self.messages[-6:]:
            role = "User" if msg.__class__.__name__ == 'HumanMessage' else "Assistant"
            history_parts.append(f"{role}: {msg.content}")
        
        return "\n".join(history_parts)
    
    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.7, "max_tokens": 1000}
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            elif response.status_code == 404:
                # Model not found, try to pull it
                pull_response = requests.post(
                    f"{self.ollama_url}/api/pull",
                    json={"name": self.model}
                )
                if pull_response.status_code == 200:
                    # Retry after pull
                    response = requests.post(
                        f"{self.ollama_url}/api/generate",
                        json={
                            "model": self.model,
                            "prompt": prompt,
                            "stream": False,
                            "options": {"temperature": 0.7, "max_tokens": 1000}
                        },
                        timeout=60
                    )
                    return response.json()["response"]
                else:
                    return f"Failed to download model {self.model}"
            else:
                return f"Ollama error: {response.status_code}"
                
        except Exception as e:
            return f"Connection error: {str(e)}"
    
    def clear_memory(self):
        self.messages = []
    
    def save_index(self, path: str):
        self.rag.save_index(path)
    
    def load_index(self, path: str):
        self.rag.load_index(path)
