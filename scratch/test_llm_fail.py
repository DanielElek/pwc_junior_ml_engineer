from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model="placeholder",
    openai_api_key="sk-no-key",
    openai_api_base="http://100.120.90.16:8080/v1",
    temperature=0,
    max_retries=0, # Don't wait
    request_timeout=5
)

try:
    print("Invoking LLM...")
    res = llm.invoke("Hello")
    print("Success")
except Exception as e:
    print(f"Caught exception: {type(e).__name__}")
    print(f"Message: {str(e)}")
