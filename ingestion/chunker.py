from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents):
    """
    Chunks text normally but keeps tables completely intact as separate chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " "]
    )

    final_chunks = []

    for doc in documents:
        page_meta = doc["metadata"]

        # Chunk narrative text
        if doc["text"]:
            text_splits = text_splitter.split_text(doc["text"])
            for split in text_splits:
                final_chunks.append({
                    "content": f"Narrative Text:\n{split}",
                    "metadata": page_meta
                })

        # Keep tables intact
        if doc["tables"]:
            for table_str in doc["tables"]:
                final_chunks.append({
                    "content": f"Financial Table:\n{table_str}",
                    "metadata": page_meta
                })

    return final_chunks