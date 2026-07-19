from langchain_core.prompts import PromptTemplate

# Prompt 1: Query Analysis (Rewriter)
QUERY_REWRITE_PROMPT_TEMPLATE = """You are an expert at technical documentation search. 
Your goal is to optimize a user's question for a semantic vector database search.
Analyze the user's question and generate an expanded query containing relevant keywords and synonyms.

If the retry_count is greater than 0, it means our previous searches failed. Try a drastically different interpretation or broader keyword set.

User Question: {question}
Retry Count: {retry_count}

Return ONLY the optimized query string. Do not include quotes or conversational text.
"""
query_rewrite_prompt = PromptTemplate(
    input_variables=["question", "retry_count"],
    template=QUERY_REWRITE_PROMPT_TEMPLATE
)

# Prompt 2: Document Grader
DOCUMENT_GRADER_PROMPT_TEMPLATE = """You are a strict relevance grader.
Your task is to determine if the provided Document Context contains information relevant to answering the User Question.
The context does not need to contain the full answer, just relevant keywords, concepts, or partial information.

User Question: {question}
Document Context: {context}

Output a JSON object with a single key "score" and the value "yes" or "no".
"""
document_grader_prompt = PromptTemplate(
    input_variables=["question", "context"],
    template=DOCUMENT_GRADER_PROMPT_TEMPLATE
)

# Prompt 3: Generation
GENERATOR_PROMPT_TEMPLATE = """You are a helpful technical assistant.
Answer the User Question strictly based on the Provided Context.
Do NOT use outside knowledge. Do NOT invent information.
If the context does not contain the answer, reply exactly with: 
"I cannot answer this based on the provided documentation."

User Question: {question}

Provided Context:
{context}

Format your response cleanly in Markdown.
"""
generator_prompt = PromptTemplate(
    input_variables=["question", "context"],
    template=GENERATOR_PROMPT_TEMPLATE
)
