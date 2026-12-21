### Parsing
Parsing is the process of reading structured and unstructured data. Your data can be in PDF, Text, HTML, SQL Database etc..

### Embedding
Convert the chunks of your data into vectors. You can use Google Gemini Embedding model, OpenAI Embedding model, Hugging Face Embedding models etc..

### Example of RAG
1. Perplexity is build on RAG pipeline.
2. Spotify uses RAG, to suggest Songs to the user.
3. Netflix uses RAG to suggest movies/series based on your history.


> Chunks should be passed to the embedding model within the context size of embedding model.


### Langchain Document Structure
This helps to store the input document in a proper structured way.
This looks like a JSON object with two key-value pairs:

```json
{
    "page_content": "The extracted page text goes here",
    "metadata": {
        "source": "document.pdf",
        "size": 5,
        "time_stamp":23042026
    }
}
```
