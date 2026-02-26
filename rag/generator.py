from groq import Groq
from configs.prompt import SYSTEM_PROMPT
import os
from dotenv import load_dotenv
load_dotenv()

def generate_answer(query, context_chunks):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    # Construct context block
    context_text = "\n\n---\n\n".join(
        [f"Source: Page {c['metadata']['page']}\nContent:\n{c['content']}" for c in context_chunks]
    )

    prompt = f"Context:\n{context_text}\n\nQuestion:\n{query}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0 # Zero temperature for factual consistency
    )

    return response.choices[0].message.content