# PAUT Assistant

## 한국어

### 필요사항
- Python 3.9 이상
- Ollama 설치 및 실행

### 최초 설치 (Windows CMD)
```cmd
cd C:\path\to\paut-assistant
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run simple_app.py --server.port 7860
```

### 다음 실행부터
```cmd
cd C:\path\to\paut-assistant
venv\Scripts\activate
streamlit run simple_app.py --server.port 7860
```

### 사용방법
1. 브라우저에서 접속: http://localhost:7860
2. 원하는 모델과 임베딩 타입 선택
3. 분석할 디렉토리 경로 입력
4. "Index Directory" 클릭 (최초 1회만)
5. 코드에 대해 질문하기 시작

### 모델
- **deepseek-r1:8b** - 빠르고 정확함
- **qwen2.5:7b-instruct** - 코드 분석에 좋음
- **deepseek-r1:latest** - 최신 버전
- **qwq:latest** - 추론 모델

### 임베딩
- **Ollama (Better)** - 신경망 임베딩 (권장)
- **TF-IDF (Fast)** - 수학적 임베딩

---

## English

### Requirements
- Python 3.9 or higher
- Ollama installed and running

### First Time Setup (Windows CMD)
```cmd
cd C:\path\to\paut-assistant
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run simple_app.py --server.port 7860
```

### Next Times
```cmd
cd C:\path\to\paut-assistant
venv\Scripts\activate
streamlit run simple_app.py --server.port 7860
```

### Usage
1. Open browser to: http://localhost:7860
2. Select your preferred model and embedding type
3. Enter directory path to analyze
4. Click "Index Directory" (first time only)
5. Start chatting about your code

### Models
- **deepseek-r1:8b** - Fast and accurate
- **qwen2.5:7b-instruct** - Good for code analysis
- **deepseek-r1:latest** - Latest version
- **qwq:latest** - Reasoning model

### Embeddings
- **Ollama (Better)** - Neural embeddings (recommended)
- **TF-IDF (Fast)** - Mathematical embeddings
