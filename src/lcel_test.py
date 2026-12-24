from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate

llm=ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    model="qwen2.5-coder-1.5b-instruct",
    temperature=0
)

prompt=ChatPromptTemplate.from_template(
    "Explain {topic} in simple words with an example."
)

chain=prompt|llm

response=chain.invoke({
    "topic": "Retrieval Augmented Generation"
})

print(response.content)

