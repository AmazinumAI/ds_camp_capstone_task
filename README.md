# DS CAMP Capstone Project 2025

# RESULT
Project Implementation: Configured and integrated components for vector product search and an autonomous LLM agent for text summarization.

Model Replacement: Replaced the initial language model configuration with the local Llama 3.1 (llama3.1) model running via Ollama to ensure stable processing and text generation.

How to Run the Project
Install all required dependencies from the requirements file:
pip install -r requirements.txt

Start the local language model using Ollama:
ollama run llama3.1

In a separate terminal window, start the FastAPI backend server:
uvicorn api:app --reload

In another terminal window, launch the Streamlit web interface:
streamlit run app.py









## Що містить це репо

Репозиторій містить простенький код для запуску Streamlit UI (веб інтерфейс) та FastAPI API (бекенд).

Веб інтерфейс дозволяє отримати результати векторного пошуку для декількох продуктів та поспілуватись із простеньким агентом для сумаризації повідомлення.

## Виконання

Спочатку виконуємо [Fork](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo) цього репозиторію.

Потім вам потрібно відредагувати наступні файли:
- [search_index.py](./src/ds_capstone/search_index.py)
- [summarizer_graph.py](./src/ds_capstone/summarizer_graph.py)
- [vectorizer.py](./src/ds_capstone/vectorizer.py)
- [api.py](./api.py)

Після того як всі файли відредаговані і всі тести працюють створюєте [Pull Request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request)

В описі Pull Request вказуєте своє ім'я та прізвище.

Вся документація та інструкції на англійській, якщо є проблеми то [перекладач](https://translate.google.com/) в поміч

Для детальних інструкцій перейдіть у [instruction.ipynb](./instruction.ipynb).