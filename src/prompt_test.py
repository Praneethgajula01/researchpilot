from langchain_core.prompts import PromptTemplate

prompt=PromptTemplate.from_template(
     """
    Answer the question using only the following context.

    Context:
    {context}

    Question:
    {question}

    Give a simple and accurate answer.
    """
)

formatted_prompt=prompt.format(
    context="RAG combines information retrieval with text generation.",
    question="What is RAG?"
)

print(formatted_prompt)