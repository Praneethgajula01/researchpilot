from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate

llm=ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    model="qwen2.5-coder-1.5b-instruct",
    temperature=0
)

prompt=ChatPromptTemplate.from_template("""
You are a context compression assistant.

User question:
{question}

Retrieved document:
{context}

Extract ONLY the information useful for answering
the user's question.

Rules:
- Do not invent facts.
- Preserve important numbers and technical terms.
- If nothing is relevant, say "No relevant information found".
- Keep the original meaning.
"""

)

compression_chain=prompt|llm

documents=[
     "The proposed model uses a transformer architecture. "
    "The paper was published in 2022.",

    "The model achieved 94.2% accuracy. "
    "It outperformed the baseline by 3.1%.",

    "The introduction discusses the history of deep learning."
]

question= "What accuracy did the proposed model achieve?"

context= "\n".join(documents)

compressed_context=compression_chain.invoke({
    "question": question,
    "context": context
})

print("\nORIGINAL CONTEXT:\n")
print(context)

print("\nCOMPRESSED CONTEXT:\n")
print(compressed_context.content)