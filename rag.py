#!/usr/bin/env python3
import os
from pathlib import Path
from typing import List, Dict, Any
import re
import json
import pickle
from collections import Counter
import math
import requests
import numpy as np

class OllamaVectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.metadatas = []
        self.ollama_url = "http://localhost:11434"
        self.embed_model = "nomic-embed-text"
    
    def _get_embedding(self, text: str) -> List[float]:
        try:
            response = requests.post(
                f"{self.ollama_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text}
            )
            if response.status_code == 200:
                return response.json()["embedding"]
            elif response.status_code == 404:
                # Model not found, try to pull it
                pull_response = requests.post(
                    f"{self.ollama_url}/api/pull",
                    json={"name": self.embed_model}
                )
                if pull_response.status_code == 200:
                    # Retry embedding after pull
                    response = requests.post(
                        f"{self.ollama_url}/api/embeddings",
                        json={"model": self.embed_model, "prompt": text}
                    )
                    return response.json()["embedding"]
                else:
                    raise Exception(f"Failed to pull model {self.embed_model}")
            else:
                raise Exception(f"Ollama embedding error: {response.status_code}")
        except Exception as e:
            raise Exception(f"Failed to get embedding: {str(e)}")
    
    def add_documents(self, docs: List[Dict]):
        for doc in docs:
            self.documents.append(doc)
            self.metadatas.append(doc['metadata'])
            embedding = self._get_embedding(doc['content'])
            self.embeddings.append(embedding)
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        if not self.documents:
            return []
        
        query_embedding = self._get_embedding(query)
        
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            if len(doc_embedding) == len(query_embedding):
                similarity = np.dot(query_embedding, doc_embedding)
                similarities.append((similarity, i))
        
        similarities.sort(reverse=True)
        
        results = []
        for _, idx in similarities[:k]:
            results.append({
                'content': self.documents[idx]['content'],
                'metadata': self.metadatas[idx]
            })
        
        return results
    
    def save_local(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(f"{path}/store.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'embeddings': self.embeddings,
                'metadatas': self.metadatas
            }, f)
    
    def load_local(self, path: str):
        with open(f"{path}/store.pkl", 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.embeddings = data['embeddings']
            self.metadatas = data['metadatas']

class SimpleEmbeddings:
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        
    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text.split()
    
    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total = len(tokens)
        return {word: count/total for word, count in tf.items()}
    
    def fit(self, documents: List[str]):
        all_tokens = []
        doc_word_sets = []
        
        for doc in documents:
            tokens = self._tokenize(doc)
            all_tokens.extend(tokens)
            doc_word_sets.append(set(tokens))
        
        self.vocab = {word: i for i, word in enumerate(set(all_tokens))}
        
        total_docs = len(documents)
        for word in self.vocab:
            doc_count = sum(1 for doc_words in doc_word_sets if word in doc_words)
            self.idf[word] = math.log(total_docs / (doc_count + 1))
    
    def embed_query(self, text: str) -> List[float]:
        tokens = self._tokenize(text)
        tf = self._compute_tf(tokens)
        
        vector = [0.0] * len(self.vocab)
        for word, tf_val in tf.items():
            if word in self.vocab:
                idx = self.vocab[word]
                vector[idx] = tf_val * self.idf.get(word, 0)
        
        norm = math.sqrt(sum(x*x for x in vector))
        if norm > 0:
            vector = [x/norm for x in vector]
        
        return vector
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return [self.embed_query(doc) for doc in documents]

class SimpleVectorStore:
    def __init__(self):
        self.embeddings_model = SimpleEmbeddings()
        self.documents = []
        self.embeddings = []
        self.metadatas = []
    
    def add_documents(self, docs: List[Dict]):
        texts = [doc['content'] for doc in docs]
        
        if not self.documents:
            all_texts = texts
        else:
            all_texts = [doc['content'] for doc in self.documents] + texts
        
        self.embeddings_model.fit(all_texts)
        
        for doc in docs:
            self.documents.append(doc)
            self.metadatas.append(doc['metadata'])
        
        self.embeddings = self.embeddings_model.embed_documents([doc['content'] for doc in self.documents])
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        if not self.documents:
            return []
        
        query_embedding = self.embeddings_model.embed_query(query)
        
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = sum(a*b for a, b in zip(query_embedding, doc_embedding))
            similarities.append((similarity, i))
        
        similarities.sort(reverse=True)
        
        results = []
        for _, idx in similarities[:k]:
            results.append({
                'content': self.documents[idx]['content'],
                'metadata': self.metadatas[idx]
            })
        
        return results
    
    def save_local(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(f"{path}/store.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'embeddings': self.embeddings,
                'metadatas': self.metadatas,
                'vocab': self.embeddings_model.vocab,
                'idf': self.embeddings_model.idf
            }, f)
    
    def load_local(self, path: str):
        with open(f"{path}/store.pkl", 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.embeddings = data['embeddings']
            self.metadatas = data['metadatas']
            self.embeddings_model.vocab = data['vocab']
            self.embeddings_model.idf = data['idf']

class RAGSystem:
    def __init__(self, use_ollama_embeddings=False):
        if use_ollama_embeddings:
            self.vectorstore = OllamaVectorStore()
        else:
            self.vectorstore = SimpleVectorStore()
    
    def parse_code_file(self, file_path: Path) -> List[Dict[str, Any]]:
        try:
            content = file_path.read_text(encoding='utf-8')
        except:
            return []
        
        chunks = self._split_text(content)
        
        documents = []
        for i, chunk in enumerate(chunks):
            metadata = {
                'source': str(file_path),
                'chunk_id': i,
                'file_type': file_path.suffix,
                'file_name': file_path.name
            }
            
            if file_path.suffix == '.cs':
                metadata.update(self._extract_cs_metadata(chunk))
            elif file_path.suffix == '.py':
                metadata.update(self._extract_py_metadata(chunk))
            
            documents.append({
                'content': chunk,
                'metadata': metadata
            })
        
        return documents
    
    def _split_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        lines = text.split('\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        for line in lines:
            line_size = len(line) + 1
            
            if current_size + line_size > chunk_size and current_chunk:
                chunks.append('\n'.join(current_chunk))
                
                overlap_lines = current_chunk[-overlap//50:] if len(current_chunk) > overlap//50 else current_chunk
                current_chunk = overlap_lines + [line]
                current_size = sum(len(l) + 1 for l in current_chunk)
            else:
                current_chunk.append(line)
                current_size += line_size
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        return chunks
    
    def _extract_cs_metadata(self, chunk: str) -> Dict[str, Any]:
        metadata = {'classes': [], 'methods': [], 'properties': []}
        
        class_matches = re.findall(r'class\s+(\w+)', chunk)
        method_matches = re.findall(r'(public|private|protected|internal)?\s*\w+\s+(\w+)\s*\([^)]*\)', chunk)
        property_matches = re.findall(r'(public|private|protected|internal)?\s*\w+\s+(\w+)\s*{\s*get', chunk)
        
        metadata['classes'] = class_matches
        metadata['methods'] = [m[1] for m in method_matches]
        metadata['properties'] = [p[1] for p in property_matches]
        
        return metadata
    
    def _extract_py_metadata(self, chunk: str) -> Dict[str, Any]:
        metadata = {'classes': [], 'functions': []}
        
        class_matches = re.findall(r'^class\s+(\w+)', chunk, re.MULTILINE)
        function_matches = re.findall(r'^def\s+(\w+)', chunk, re.MULTILINE)
        
        metadata['classes'] = class_matches
        metadata['functions'] = function_matches
        
        return metadata
    
    def ingest_directory(self, directory_path: str) -> Dict[str, int]:
        if not os.path.exists(directory_path):
            raise ValueError("Directory not found")
        
        all_documents = []
        code_extensions = {'.cs', '.py', '.js', '.ts', '.cpp', '.h', '.java', '.md', '.txt'}
        files_processed = 0
        
        for file_path in Path(directory_path).rglob('*'):
            if file_path.suffix.lower() in code_extensions and file_path.is_file():
                documents = self.parse_code_file(file_path)
                all_documents.extend(documents)
                files_processed += 1
        
        if not all_documents:
            raise ValueError("No processable files found")
        
        self.vectorstore.add_documents(all_documents)
        
        return {
            'files_processed': files_processed,
            'chunks_created': len(all_documents)
        }
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self.vectorstore.documents:
            return []
        
        # First try to get documentation files
        doc_extensions = {'.md', '.txt', '.rst', '.adoc'}
        doc_results = []
        code_results = []
        
        all_results = self.vectorstore.similarity_search(query, k=k*2)
        
        for doc in all_results:
            file_ext = doc['metadata'].get('file_type', '').lower()
            if file_ext in doc_extensions:
                doc_results.append(doc)
            else:
                code_results.append(doc)
        
        # Prioritize docs: take more docs if available, fill rest with code
        final_results = []
        doc_count = min(len(doc_results), max(1, k//2))  # At least 1 doc if available
        code_count = k - doc_count
        
        final_results.extend(doc_results[:doc_count])
        final_results.extend(code_results[:code_count])
        
        # Convert to expected format
        results = []
        for doc in final_results:
            result = {
                'content': doc['content'],
                'file_path': doc['metadata']['source'],
                'file_name': doc['metadata']['file_name'],
                'file_type': doc['metadata']['file_type'],
                'chunk_id': doc['metadata']['chunk_id']
            }
            
            if 'classes' in doc['metadata']:
                result['classes'] = doc['metadata']['classes']
            if 'methods' in doc['metadata']:
                result['methods'] = doc['metadata']['methods']
            if 'functions' in doc['metadata']:
                result['functions'] = doc['metadata']['functions']
            if 'properties' in doc['metadata']:
                result['properties'] = doc['metadata']['properties']
            
            results.append(result)
        
        return results
    
    def save_index(self, path: str):
        self.vectorstore.save_local(path)
    
    def load_index(self, path: str):
        if os.path.exists(f"{path}/store.pkl"):
            self.vectorstore.load_local(path)
