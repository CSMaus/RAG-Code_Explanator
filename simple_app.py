#!/usr/bin/env python3
import streamlit as st
from pathlib import Path
from chat_engine import ChatEngine

def main():
    st.set_page_config(page_title="PAUT Assistant", layout="wide")
    
    st.title("PAUT Assistant")
    
    # Initialize chat engine
    if 'chat_engine' not in st.session_state:
        st.session_state.chat_engine = ChatEngine()
    
    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar for indexing
    with st.sidebar:
        st.header("Settings")
        
        # Model selection
        model = st.selectbox("Model", 
            ["deepseek-r1:8b", "qwen2.5:7b-instruct", "deepseek-r1:latest", "qwq:latest"],
            index=0)
        st.session_state.chat_engine.model = model
        
        # Embedding type selection
        embedding_type = st.selectbox("Embeddings", 
            ["Ollama (Better)", "TF-IDF (Fast)"],
            index=0)
        
        st.header("Code Indexing")
        dir_path = st.text_input("Directory Path", value=str(Path.cwd()))
        
        if st.button("Index Directory"):
            with st.spinner("Indexing..."):
                use_ollama = embedding_type == "Ollama (Better)"
                result = st.session_state.chat_engine.index_codebase(dir_path, use_ollama_embeddings=use_ollama)
                st.success(result)
        
        if st.button("Clear Chat"):
            st.session_state.chat_engine.clear_memory()
            st.session_state.messages = []
            st.rerun()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about your code..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.chat_engine.chat(prompt)
                st.markdown(response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()
