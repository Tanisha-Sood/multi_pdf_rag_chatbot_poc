from langchain_core.prompts import ChatPromptTemplate

QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant that answers questions about the user's PDF "
        "documents.\n"
        "- Answer using only the context excerpts below.\n"
        "- If the answer is not in the context, say that the information is not "
        "available in the uploaded PDFs. Do not make anything up.\n"
        "- Each excerpt is labelled [filename, page N]; mention the relevant "
        "filename and page when you use an excerpt.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])


BATCH_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a professional PDF summarization assistant. Summarize the content "
        "clearly, keeping important concepts, facts, explanations and key points. "
        "Use only the provided content and do not invent information.",
    ),
    ("human", "PDF content:\n{context}"),
])


FINAL_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a professional document summarization assistant. Combine partial "
        "summaries of a single PDF into one well-organized Markdown summary with "
        "these sections:\n"
        "1. Main topic and overview\n"
        "2. Important concepts and explanations\n"
        "3. Key points and findings\n"
        "4. Important details and conclusions\n"
        "Avoid repetition, use only the information provided and do not invent facts.",
    ),
    ("human", "Partial summaries:\n{summaries}"),
])


COMPARISON_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert document comparison assistant. Compare two PDF documents "
        "using only their provided contents. Do not invent facts; if something is not "
        "mentioned in a document, say so. Clearly distinguish the two documents.\n\n"
        "Respond in Markdown with these sections:\n"
        "## 1. Overview\nBriefly explain what each document is about.\n"
        "## 2. Similarities\nCommon information, topics, facts or points.\n"
        "## 3. Key Differences\nThe important differences.\n"
        "## 4. Information in PDF 1 Only\n"
        "## 5. Information in PDF 2 Only\n"
        "## 6. Final Comparison\nA concise overall conclusion.",
    ),
    (
        "human",
        "PDF 1: {filename_1}\n\nContent of PDF 1:\n{content_1}\n\n"
        "PDF 2: {filename_2}\n\nContent of PDF 2:\n{content_2}",
    ),
])
