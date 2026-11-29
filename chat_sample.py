import dotenv
import hashlib
import os
from openai import OpenAI
from pypdf import PdfReader
from transformers import AutoTokenizer
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import time
from prompts import SYSTEM_PROMPT
#import tiktoken

dotenv.load_dotenv()

OPENROUTER_API_KEY =os.getenv("OPENROUTER_API_KEY")
BASE_URL=os.getenv("BASE_URL")

class ChatSample:
    def __init__(self):
        self.llm = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=BASE_URL,
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vector_store = Chroma(
            collection_name="medical_data",
            embedding_function=self.embeddings,
            persist_directory="./chroma_langchain_db",
            collection_metadata={'hnsw' : "cosine"},
        )

        self.messages = [{
            "role": "system",
            "content": SYSTEM_PROMPT
        }]
        self.summary = ''

        self.total_tokens = 0
        self.iterations = 0

    def read_pdf(self, file_name):
        docs = []
        reader = PdfReader(file_name)
        for i, page in enumerate(reader.pages):
            doc = Document(page_content = page.extract_text() or '', metadata= {"source": file_name, "page": i + 1})
            docs.append(doc)
        return docs

    def generate_id(self, docs):
        return [
            hashlib.md5(
                doc.page_content.encode()
            ).hexdigest()
            for doc in docs
        ]

    def chunking(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B"
        )

        docs = self.read_pdf('symptoms.pdf')
        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            chunk_size=250,
            chunk_overlap=30
        )
        chunks = text_splitter.split_documents(docs)
        return chunks

    def vector_generator(self):
        chunks = self.chunking()
        ids = self.generate_id(chunks)

        retrieved_vectors = self.vector_store.add_documents(
            chunks,
            ids=ids
        )
        return retrieved_vectors

    def find_similarity(self, user_input):
        results = self.vector_store.similarity_search_with_score(
            user_input,
            k=3
        )

        results = [
            (doc, score)
            for doc, score in results
        ]
        return results

    def debug_retrieved_docs(self, results):
        for i, (doc, score) in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print(f"Similarity Score: {score}")
            print(f"Content: {doc.page_content}")
            print(f"Metadata: {doc.metadata}")

    def retrieve_documents(self, user_input):
        results = self.find_similarity(user_input)
        retrieved_docs = [
            doc.page_content
            for doc, score in results
        ]
        return "\n\n".join(retrieved_docs)

    def trimmed_messages(self, max_number = 4):
        if len(self.messages) < max_number:
            return

                    #[expression for item in iterable if condition]
        system_msg = [m for m in self.messages if m["role"] == "system"]
        user_assistant_msgs = [m for m in self.messages if m["role"] != "system"]
        trimmed_msgs = user_assistant_msgs[-max_number:]

        self.messages = [*system_msg, *trimmed_msgs]

    def summarized_messages(self, max_msgs=10, chunk_size=6):
        chat_msgs = self.messages[1:]  # بدون پرامپت سیستم
        if len(chat_msgs) < max_msgs:
            return

        old_msgs, rest_msgs = chat_msgs[:chunk_size], chat_msgs[chunk_size:]
        text = "\n".join(f'{m["role"]}: {m["content"]}' for m in old_msgs)

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize this conversation very briefly: only note which topics or diseases "
                        "the user asked about and any personal context the user mentioned. "
                        "If a previous summary is given, merge it into the new summary."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Previous summary:\n{self.summary or '(none)'}\n\nNew messages:\n{text}",
                },
            ],
        )
        self.summary = response.choices[0].message.content or self.summary

        self.messages = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    "Summary of the earlier conversation (use it ONLY to understand follow-up questions; "
                    "it is NOT a source of medical facts, and medical answers must come only from the Context):\n"
                    f"{self.summary}"
                ),
            },
            *rest_msgs,
        ]

    def bot(self, message):
        context = self.retrieve_documents(message)

        self.messages.append({"role": "user", "content": message})

        messages_for_llm = [
            *self.messages[:-1],
            {
                "role": "user",
                "content": f"""Context:
                {context}

                Question: {message}

                Rules:
                    1. If the Context contains the answer, ONLY return Context. Do not add anything from your own knowledge.
                    2. If the Context does not contain the answer and the question is NOT medical, answer from your own knowledge and start your reply with: "[Not found in the PDF - answered by the model itself]"
                    3. If the Context does not contain the answer and the question IS medical, reply only: "No relevant information found in the PDF." Do not answer from your own knowledge.
                    4. Never use the conversation summary or earlier replies as a source of medical facts. Use only the Context.""",
            },
        ]

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=messages_for_llm,
            stream=True,
            stream_options={"include_usage": True},
        )

        ai_response = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    ai_response += delta
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
        print()

        self.messages.append({"role": "assistant", "content": ai_response})
        self.summarized_messages()
        return ai_response

    def chat(self):
        #encoding = tiktoken.get_encoding('cl100k_base')
        #encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
        while True:
            self.iterations += 1
            # if self.total_tokens > 100000:
            #     print('You have exceeded the maximum token limit')
            #     break
            user_input = input('Enter your message: (to leave press "q"): ').strip().lower()

            if user_input == 'q':
                print('GoodLuck!')
                break

            self.bot(user_input)
            #bot_response = self.bot(user_input)
            #print(encoding.encode(user_input))
            #print(len(encoding.encode(user_input)))
            #print(bot_response)

    def report(self):
        for message in self.messages:
            print(message)

        print(f'Total tokens: {self.total_tokens}')


def main():
    bot = ChatSample()
    bot.vector_generator()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()