import streamlit as st
import os
import chromadb
import boto3
import json
from groq import Groq
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# --- CONFIG ---
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "school-docs-v1"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# --- SETUP ---
st.set_page_config(page_title="Pulse-Lite RAG", layout="wide")

@st.cache_resource
def setup_resources():
    # 1. Setup AWS Bedrock (Titan v2)
    try:
        bedrock = boto3.client(service_name='bedrock-runtime', region_name='us-east-1')
    except Exception as e:
        st.error(f"❌ AWS Connection Failed: {e}")
        return None, None, None

    # 2. Setup Groq (LLM)
    groq_client = Groq(api_key=GROQ_API_KEY)
    
    # 3. Connect to ChromaDB (Manual Embeddings)
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    
    return bedrock, groq_client, collection

bedrock, groq_client, collection = setup_resources()

# --- HELPER: AWS TITAN EMBEDDING ---
def get_embedding(text):
    """Manually generate vector using AWS Titan v2"""
    body = json.dumps({
        "inputText": text,
        "dimensions": 1024, # Ensure this matches your ingestion!
        "normalize": True
    })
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
        st.error(f"Error calling AWS Titan: {e}")
        return []

# --- HELPER: RENDER MESSAGE (The New UI) ---
def render_message(role, content, sources=None, images=None):
    """
    Renders a chat message with an optional expandable source section.
    """
    with st.chat_message(role):
        st.markdown(content)
        
        # Only show sources for the Assistant
        if role == "assistant" and (sources or images):
            # 1. THE EXPANDER (Keeps UI Clean)
            with st.expander("🔎 View Context & Visuals (Click to Open)"):
                tab1, tab2 = st.tabs(["📄 Source Text", "🖼️ Visual Evidence"])
                
                # TAB 1: Raw Text Sources
                with tab1:
                    if sources:
                        for i, source_text in enumerate(sources):
                            st.markdown(f"**Chunk {i+1}:**")
                            # Show the raw text so user can verify
                            st.caption(source_text) 
                            st.divider()
                    else:
                        st.info("No text context used.")

                # TAB 2: Images (Tables/Figures)
                with tab2:
                    if images:
                        cols = st.columns(3)
                        for i, img_path in enumerate(images):
                            with cols[i % 3]:
                                if os.path.exists(img_path):
                                    st.image(img_path, caption=f"Source {i+1}", use_container_width=True)
                                else:
                                    st.warning(f"Image not found: {img_path}")
                    else:
                        st.info("No visual matches found.")

# --- MAIN APP ---
st.title("🦁 Lockwood SchoolBot")
st.caption("Powered by Pulse-Lite | AWS Titan v2 | Atomic Chunking")

# 1. Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render past messages using the new helper
for msg in st.session_state.messages:
    render_message(
        msg["role"], 
        msg["content"], 
        msg.get("sources"), 
        msg.get("images")
    )

# 2. User Input
if prompt := st.chat_input("Ask about the newsletter (e.g., 'What is the price of pizza?')"):
    # Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message("user", prompt)

    # 3. Process (RAG Pipeline)
    with st.spinner("Thinking..."):
        # A. Get Vector (AWS Titan)
        query_vec = get_embedding(prompt)
        
        if query_vec:
            # B. Query Chroma (Using Vectors)
            results = collection.query(query_embeddings=[query_vec], n_results=5)
            
            # C. Extract Data
            retrieved_docs = results['documents'][0] if results['documents'] else []
            retrieved_meta = results['metadatas'][0] if results['metadatas'] else []
            
            # D. Build Context
            context_str = ""
            images_found = []
            seen_images = set()

            for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_meta)):
                context_str += f"\nSOURCE {i+1} ({meta.get('type', 'text')}):\n{doc}\n"
                
                # Collect Images (Deduplicated)
                if meta.get('type') == 'table' and 'image_path' in meta:
                    img_path = meta['image_path']
                    if img_path not in seen_images:
                        images_found.append(img_path)
                        seen_images.add(img_path)
            
            # E. Generate Answer (Groq)
            system_prompt = "You are a helpful school assistant. Answer strictly based on the provided context."
            try:
                resp = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {prompt}"}
                    ],
                    model="meta-llama/llama-4-scout-17b-16e-instruct", 
                    temperature=0
                )
                answer = resp.choices[0].message.content
            except Exception as e:
                answer = f"⚠️ Error generating response: {e}"
        else:
            answer = "⚠️ Failed to generate embeddings. Check AWS Connection."
            retrieved_docs = []
            images_found = []

    # 4. Display Assistant Message (New UI)
    render_message("assistant", answer, retrieved_docs, images_found)

    # 5. Save to History (With Sources!)
    st.session_state.messages.append({
        "role": "assistant", 
        "content": answer,
        "sources": retrieved_docs, 
        "images": images_found
    })
    

# import streamlit as st
# import os
# import chromadb
# from chromadb.utils import embedding_functions
# from groq import Groq
# from dotenv import load_dotenv, find_dotenv

# load_dotenv(find_dotenv())

# # --- CONFIG ---
# CHROMA_PATH = "chroma_db"
# COLLECTION_NAME = "school-docs-v1"
# GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# # --- SETUP ---
# st.set_page_config(page_title="Pulse-Lite RAG", layout="wide")

# @st.cache_resource
# def setup_resources():
#     ef = embedding_functions.SentenceTransformerEmbeddingFunction(
#         model_name="all-MiniLM-L6-v2"
#     )
#     groq_client = Groq(api_key=GROQ_API_KEY)
#     chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
#     collection = chroma_client.get_collection(
#         name=COLLECTION_NAME, 
#         embedding_function=ef 
#     )
#     return groq_client, collection

# groq_client, collection = setup_resources()

# # --- HELPER: RENDER MESSAGE ---
# def render_message(role, content, sources=None, images=None):
#     """
#     Renders a chat message with an optional expandable source section.
#     """
#     with st.chat_message(role):
#         st.markdown(content)
        
#         # Only show sources for the Assistant
#         if role == "assistant" and (sources or images):
#             with st.expander("🔎 View Context & Visuals (Click to Open)"):
#                 tab1, tab2 = st.tabs(["📄 Text Sources", "🖼️ Related Visuals"])
                
#                 # TAB 1: Text Context
#                 with tab1:
#                     if sources:
#                         for i, source_text in enumerate(sources):
#                             st.markdown(f"**Source {i+1}:**")
#                             st.caption(source_text[:500] + "..." if len(source_text) > 500 else source_text)
#                             st.divider()
#                     else:
#                         st.info("No text context retrieved.")

#                 # TAB 2: Visual Evidence
#                 with tab2:
#                     if images:
#                         cols = st.columns(3)
#                         for i, img_path in enumerate(images):
#                             with cols[i % 3]:
#                                 if os.path.exists(img_path):
#                                     st.image(img_path, caption=f"Figure {i+1}", use_container_width=True)
#                     else:
#                         st.info("No visual matches found for this query.")


# # --- UI LAYOUT ---
# st.title("🦁 Lockwood SchoolBot")
# st.caption("Powered by Pulse-Lite | Free Embeddings | Multi-Modal")

# # 1. Chat History
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# for msg in st.session_state.messages:
#     render_message(
#         msg["role"], 
#         msg["content"], 
#         msg.get("sources"), 
#         msg.get("images")
#     )

# # 2. User Input
# if prompt := st.chat_input("Ask about the newsletter..."):
#     # Show User Message
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     render_message("user", prompt)

#     # Process
#     with st.spinner("Thinking..."):
#         # Query DB
#         results = collection.query(query_texts=[prompt], n_results=5)
        
#         # Extract Data
#         retrieved_docs = results['documents'][0] if results['documents'] else []
#         retrieved_meta = results['metadatas'][0] if results['metadatas'] else []
        
#         # Build Context String for LLM
#         context_str = "\n".join(retrieved_docs)
        
#         # Extract Images (Deduplicated)
#         images_found = []
#         seen_images = set()
#         for meta in retrieved_meta:
#             if 'image_path' in meta:
#                 img_path = meta['image_path']
#                 if img_path not in seen_images:
#                     images_found.append(img_path)
#                     seen_images.add(img_path)

#         # Generate Answer
#         system_prompt = "You are a helpful assistant. Answer strictly based on the context provided."
#         try:
#             resp = groq_client.chat.completions.create(
#                 messages=[
#                     {"role": "system", "content": system_prompt},
#                     {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {prompt}"}
#                 ],
#                 model="meta-llama/llama-4-scout-17b-16e-instruct",
#                 temperature=0
#             )
#             answer = resp.choices[0].message.content
#         except Exception as e:
#             answer = f"⚠️ Error generating response: {e}"

#     # 3. Show Assistant Message with Sources
#     render_message("assistant", answer, retrieved_docs, images_found)

#     # 4. Save to History (Including sources so they persist!)
#     st.session_state.messages.append({
#         "role": "assistant", 
#         "content": answer,
#         "sources": retrieved_docs, # Save text chunks
#         "images": images_found     # Save image paths
#     })