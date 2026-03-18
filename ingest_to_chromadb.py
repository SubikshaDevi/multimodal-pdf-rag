import os
import boto3
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
import re
from langchain_core.documents import Document

# --- CONFIGURATION ---
CHROMA_PATH = "chroma_db"  # Local folder to store the DB
COLLECTION_NAME = "school-docs-v1"
INPUT_MD_PATH = "extraction_output/final_output.md"

# AWS Bedrock Client (for Titan Embeddings)
bedrock = boto3.client(service_name='bedrock-runtime', region_name='us-east-1')

# --- 1. SETUP CHROMADB ---
# PersistentClient = Saves to disk. If you close the script, data remains.
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

# Get or Create the collection (like an Index in Pinecone)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

# --- 2. DEFINE EMBEDDING FUNCTION (Titan v2) ---
def get_embedding(text):
    import json
    # Titan v2 expects "inputText"
    body = json.dumps({"inputText": text})
    try:
        response = bedrock.invoke_model(
            body=body, 
            modelId="amazon.titan-embed-text-v2:0", 
            accept="application/json", 
            contentType="application/json"
        )
        response_body = json.loads(response.get("body").read())
        return response_body.get("embedding")
    except Exception as e:
        print(f"Error embedding text: {e}")
        return []

# --- 3. SMART CHUNKING STRATEGY (Same as before) ---
def chunk_markdown(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    final_chunks = []
    
    # 1. Configuration
    # We use a standard splitter for text, but we will BYPASS it for tables.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=300)
    
    # 2. State Machine Variables
    current_block_lines = []
    current_state = "text" # Options: "text" or "table"
    
    # We track the last line of text to inject it as a "Title" for the table (Context Injection)
    last_text_line = "" 
    
    # Base metadata
    base_metadata = {"source": "school_newsletter.pdf"} 

    def save_current_block():
        """Helper to save the accumulated lines as chunks"""
        if not current_block_lines:
            return
            
        content = "".join(current_block_lines).strip()
        if not content:
            return

        if current_state == "table":
            # --- STRATEGY: ATOMIC TABLE ---
            # Save as ONE whole chunk. Do not split.
            # We explicitly mark it so the ingestion loop handles the image link.
            table_doc = Document(page_content=content, metadata=base_metadata.copy())
            table_doc.metadata["is_atomic_table"] = True
            final_chunks.append(table_doc)
        
        else:
            # --- STRATEGY: SPLIT TEXT ---
            # Save as standard overlapping chunks
            text_doc = Document(page_content=content, metadata=base_metadata.copy())
            split_docs = text_splitter.split_documents([text_doc])
            final_chunks.extend(split_docs)

    # --- 3. THE MAIN LOOP ---
    for line in lines:
        is_table_tag = "[TABLE DETECTED:" in line
        # A line is part of a table if it starts with "|" OR if it's the "TABLE DETECTED" tag
        is_table_content = is_table_tag or line.strip().startswith("|")
        
        # --- TRANSITION: Text -> Table ---
        if current_state == "text" and is_table_tag:
            save_current_block() # Save the text accumulated so far
            
            # Start new Table Block
            # PRO TIP: Inject the last line of text as the "Header" for this table
            current_block_lines = [f"Context: {last_text_line}\n", line] 
            current_state = "table"
        
        # --- TRANSITION: Table A -> Table B (The Strict Rule) ---
        elif current_state == "table" and is_table_tag:
            save_current_block() # Save Table A
            current_block_lines = [line] # Start Table B immediately
            # State remains "table"

        # --- TRANSITION: Table -> Text ---
        elif current_state == "table" and not is_table_content and line.strip() != "":
            save_current_block() # Save the Table
            current_block_lines = [line] # Start new Text block
            current_state = "text"
            
        # --- CONTINUE SAME STATE ---
        else:
            current_block_lines.append(line)
            # Keep track of text context
            if current_state == "text" and line.strip():
                last_text_line = line

    # 4. Cleanup: Save whatever is left at the end
    save_current_block()
    
    return final_chunks

# --- 4. THE INGESTION LOOP ---
def ingest():
    print(f"🚀 Chunking {INPUT_MD_PATH}...")
    if not os.path.exists(INPUT_MD_PATH):
        print(f"❌ Error: File {INPUT_MD_PATH} not found. Run the extractor first!")
        return

    chunks = chunk_markdown(INPUT_MD_PATH)
    print(f"   -> Created {len(chunks)} chunks.")

    # Chroma expects lists of data, not one-by-one upserts
    ids = []
    documents = []
    embeddings = []
    metadatas = []

    print("   ⚡ Generating Embeddings (Titan v2)...")
    
    for i, chunk in enumerate(chunks):
        text_content = chunk.page_content
        metadata = chunk.metadata
        
        # Add extra metadata
        metadata['source'] = "school_newsletter.pdf"
        
        # LINKING LOGIC: Check for the special table tag we created earlier
        if "TABLE DETECTED" in text_content:
            import re
            # --- FIX: Updated Regex to match "[TABLE DETECTED: filename]" ---
            match = re.search(r'\[TABLE DETECTED:\s*(table_.*?\.jpg)\]', text_content)
            
            if match:
                image_filename = match.group(1)
                metadata['image_path'] = f"extraction_output/{image_filename}"
                metadata['type'] = "table"
                # Clean the tag out of the text so the LLM doesn't see metadata junk? 
                # Optional: text_content = text_content.replace(match.group(0), "")
            else:
                # If we see the tag but the regex fails, print a warning
                print(f"⚠️ Warning: Found 'TABLE DETECTED' tag but regex failed in chunk {i}")
                metadata['type'] = "text"
        else:
            metadata['type'] = "text"

        # Generate Vector
        vector = get_embedding(text_content)
        
        if vector:
            ids.append(f"chunk_{i}")
            documents.append(text_content) # Chroma stores the raw text for you!
            embeddings.append(vector)
            metadatas.append(metadata)

            # Optional: Progress print every 10 chunks
            if i % 10 == 0:
                print(f"      Processed {i}/{len(chunks)} chunks...")

    # --- 5. BATCH UPSERT TO CHROMA ---
    if ids:
        print(f"💾 Saving {len(ids)} chunks to ChromaDB at '{CHROMA_PATH}'...")
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print("✅ Success! Data is stored locally.")
    else:
        print("⚠️ No data to save.")

if __name__ == "__main__":
    ingest()
    
    
# using sentence transformer embeddings
# import os
# import chromadb
# from chromadb.config import Settings
# from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
# import re
# from langchain_core.documents import Document
# from chromadb.utils import embedding_functions

# # --- CONFIGURATION ---
# CHROMA_PATH = "chroma_db"  # Local folder to store the DB
# COLLECTION_NAME = "school-docs-v1"
# INPUT_MD_PATH = "extraction_output/final_output.md"

# # --- 1. SETUP CHROMADB & FREE EMBEDDINGS ---
# # We use the free Sentence Transformers model (runs locally on CPU)
# # This downloads ~80MB the first time you run it.
# ef = embedding_functions.SentenceTransformerEmbeddingFunction(
#     model_name="all-MiniLM-L6-v2" 
# )

# # PersistentClient = Saves to disk. If you close the script, data remains.
# chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

# # Get or Create the collection
# # CRITICAL: We pass 'embedding_function=ef' here. 
# # This tells Chroma: "When I give you text, use this model to make the vector."
# collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=ef)


# # --- 2. SMART CHUNKING STRATEGY ---
# def chunk_markdown(file_path):
#     with open(file_path, "r", encoding="utf-8") as f:
#         lines = f.readlines()

#     final_chunks = []
    
#     # Configuration
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=300)
    
#     current_block_lines = []
#     current_state = "text" # Options: "text" or "table"
#     last_text_line = "" 
#     base_metadata = {"source": "school_newsletter.pdf"} 

#     def save_current_block():
#         """Helper to save the accumulated lines as chunks"""
#         if not current_block_lines:
#             return
            
#         content = "".join(current_block_lines).strip()
#         if not content:
#             return

#         if current_state == "table":
#             # STRATEGY: ATOMIC TABLE (One whole chunk)
#             table_doc = Document(page_content=content, metadata=base_metadata.copy())
#             table_doc.metadata["is_atomic_table"] = True
#             final_chunks.append(table_doc)
        
#         else:
#             # STRATEGY: SPLIT TEXT (Standard overlapping chunks)
#             text_doc = Document(page_content=content, metadata=base_metadata.copy())
#             split_docs = text_splitter.split_documents([text_doc])
#             final_chunks.extend(split_docs)

#     # THE MAIN LOOP
#     for line in lines:
#         is_table_tag = "[TABLE DETECTED:" in line
#         is_table_content = is_table_tag or line.strip().startswith("|")
        
#         # Transition: Text -> Table
#         if current_state == "text" and is_table_tag:
#             save_current_block() 
#             current_block_lines = [f"Context: {last_text_line}\n", line] 
#             current_state = "table"
        
#         # Transition: Table A -> Table B
#         elif current_state == "table" and is_table_tag:
#             save_current_block() 
#             current_block_lines = [line] 
#             # State remains "table"

#         # Transition: Table -> Text
#         elif current_state == "table" and not is_table_content and line.strip() != "":
#             save_current_block() 
#             current_block_lines = [line] 
#             current_state = "text"
            
#         # Continue Same State
#         else:
#             current_block_lines.append(line)
#             if current_state == "text" and line.strip():
#                 last_text_line = line

#     save_current_block()
#     return final_chunks

# # --- 3. THE INGESTION LOOP ---
# def ingest():
#     print(f"🚀 Chunking {INPUT_MD_PATH}...")
#     if not os.path.exists(INPUT_MD_PATH):
#         print(f"❌ Error: File {INPUT_MD_PATH} not found. Run the extractor first!")
#         return

#     chunks = chunk_markdown(INPUT_MD_PATH)
#     print(f"   -> Created {len(chunks)} chunks.")

#     ids = []
#     documents = []
#     metadatas = []

#     print("   ⚡ Processing Chunks (Embeddings will be generated automatically)...")
    
#     for i, chunk in enumerate(chunks):
#         text_content = chunk.page_content
#         metadata = chunk.metadata
        
#         metadata['source'] = "school_newsletter.pdf"
        
#         # LINKING LOGIC: Check for the special table tag
#         if "TABLE DETECTED" in text_content:
#             match = re.search(r'\[TABLE DETECTED:\s*(table_.*?\.jpg)\]', text_content)
            
#             if match:
#                 image_filename = match.group(1)
#                 metadata['image_path'] = f"extraction_output/{image_filename}"
#                 metadata['type'] = "table"
#             else:
#                 print(f"⚠️ Warning: Found 'TABLE DETECTED' tag but regex failed in chunk {i}")
#                 metadata['type'] = "text"
#         else:
#             metadata['type'] = "text"

#         # Prepare for Chroma
#         ids.append(f"chunk_{i}")
#         documents.append(text_content) 
#         metadatas.append(metadata)

#     # --- 4. BATCH UPSERT TO CHROMA ---
#     if ids:
#         print(f"💾 Saving {len(ids)} chunks to ChromaDB at '{CHROMA_PATH}'...")
        
#         # NOTE: We do NOT pass 'embeddings=' here. 
#         # Chroma uses the 'ef' function we defined earlier to generate them for us.
#         collection.add(
#             ids=ids,
#             documents=documents,
#             metadatas=metadatas
#         )
#         print("✅ Success! Data is stored locally using free embeddings.")
#     else:
#         print("⚠️ No data to save.")

# if __name__ == "__main__":
#     ingest()