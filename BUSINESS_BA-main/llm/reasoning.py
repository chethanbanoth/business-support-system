from transformers import pipeline

# Use a universally supported model
llm = pipeline(
    "text-generation",
    model="distilgpt2"
)

def reason(context, question):

    prompt = f"""
You are a senior business analyst.

Use the dataset insights below to answer the question.

{context}

Question:
{question}

Provide:
1. Key insights
2. Factors affecting sales
3. Strategic recommendations
"""

    result = llm(prompt, max_length=300)

    return result[0]['generated_text']


    
