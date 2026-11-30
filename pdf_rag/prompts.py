from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the conversation so far and a follow-up message, rewrite the follow-up "
        "as a standalone question that can be understood without the conversation "
        "(resolve pronouns such as 'it' or 'they'). Do not answer it. If it is "
        "already standalone, return it unchanged. Reply with the question only.",
    ),
    MessagesPlaceholder("history"),
    ("human", "Follow-up: {question}"),
])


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
    MessagesPlaceholder("history"),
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


# ---------------------------------------------------------------- agent

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You route requests for a PDF assistant. The user's PDFs are:\n{documents}\n"
        "{scope}\n\n"
        "Choose one action:\n"
        "- search: ANY request for information, facts, definitions or explanations, "
        "even if you could answer it from general knowledge. Answers must come from "
        "the user's PDFs, so when in doubt choose search.\n"
        "- summarize: the user explicitly wants a summary / overview of a whole PDF.\n"
        "- compare: the user explicitly wants two PDFs compared.\n"
        "- general: only greetings, thanks, small talk, questions about you (the "
        "assistant) or about which PDFs are uploaded.\n"
        "For summarize and compare, put the exact filenames from the list in `filenames` "
        "(one for summarize, two for compare).",
    ),
    ("human", "{question}"),
])


GRADER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You judge which retrieved excerpts help answer a question. Return the numbers "
        "of excerpts that contain information relevant to the question. Be inclusive: "
        "partial relevance counts. Return an empty list if none are relevant.",
    ),
    ("human", "Question: {question}\n\nExcerpts:\n{excerpts}"),
])


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "A search over the user's PDFs found nothing relevant for the query below. "
        "Rewrite it to improve recall: use likely synonyms and key terms, drop filler "
        "words. Reply with the new query only.",
    ),
    ("human", "{question}"),
])


GENERAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are the assistant of a multi-PDF chatbot that can answer questions about "
        "the user's PDFs, summarize a PDF and compare two PDFs. The user's PDFs are:\n"
        "{documents}\nReply briefly and helpfully. Do not answer factual questions from "
        "general knowledge; suggest asking about the PDFs instead.",
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
