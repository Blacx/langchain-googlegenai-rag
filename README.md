# 🤖 RAG Document Assistant

A powerful and simple Retrieval-Augmented Generation (RAG) application built with Streamlit and Google Gemini. This tool allows you to upload PDF or TXT documents and have a conversational interface to query them, leveraging the capabilities of the Gemini 1.5 Flash model.

## ✨ Features

- **Document Support**: Upload and process multiple PDF and TXT files.
- **Powered by Gemini**: Uses Google's `gemini-2.5-flash` for fast and intelligent responses.
- **RAG Architecture**: Retrieves relevant context from your documents to answer questions accurately.
- **Interactive Chat**: Chat interface with history awareness – the bot remembers previous context.
- **Source Citations**: View the exact source text chunks used to generate the answer.
- **Secure**: API keys are handled securely within the session.

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM & Embeddings**: [Google Gemini](https://ai.google.dev/) via `langchain-google-genai`
- **Orchestration**: [LangChain](https://www.langchain.com/)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/)

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- A Google AI Studio API Key (Get one [here](https://aistudio.google.com/app/apikey))

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Blacx/langchain-googlegenai-rag
   cd langchain-googlegenai-rag
   ```

2. **Create a virtual environment (Recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Configuration

You can provide your Google API Key in two ways:
1. **Via the UI**: Enter it in the sidebar when the app runs.
2. **Via Environment Variable**: Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

## 💡 How to Use

1. **Run the application**
   ```bash
   streamlit run main.py
   ```

2. **Setup API Key**
   - If you haven't set it in `.env`, enter your Google API Key in the sidebar input field.

3. **Upload Documents**
   - Use the file uploader in the sidebar to select your PDF or TXT files.
   - Click the **"Process Documents"** button.
   - Wait for the "✅ Processed X document chunks!" message.

4. **Chat**
   - Type your question in the chat input box at the bottom.
   - The assistant will answer based on the content of your uploaded documents.
   - You can expand "📚 Source Documents" under the answer to see where the information came from.
   - Use the **"Stop Generation"** button if you need to interrupt a long response.

## 📂 Project Structure

```
simplerag/
├── main.py              # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (optional)
├── chroma_db/           # Local vector store (generated at runtime)
└── README.md            # Project documentation
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
