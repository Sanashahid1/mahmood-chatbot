"""
MAHMOOD GROUP CHATBOT - ULTIMATE VERSION
With Google Search Backup!
"""

import streamlit as st
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
from duckduckgo_search import DDGS

# Configuration
CHUNKS_PATH = "mahmood_chunks.json"
DATABASE_PATH = "chromadb"

# Initialize
@st.cache_resource
def init_chatbot():
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    client = chromadb.PersistentClient(path=DATABASE_PATH)
    
    try:
        collection = client.get_collection("mahmood_group_knowledge")
    except:
        collection = client.create_collection("mahmood_group_knowledge")
        if os.path.exists(CHUNKS_PATH):
            with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            batch_size = 50
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i+batch_size]
                texts = [chunk['text'] for chunk in batch]
                ids = [f"chunk_{i+j}" for j in range(len(batch))]
                metadatas = [{'source': chunk['source'], 'chunk_id': chunk['chunk_id']} for chunk in batch]
                embeddings = embedding_model.encode(texts).tolist()
                collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)
    
    return embedding_model, collection

def search_knowledge_base(query, embedding_model, collection, top_k=3):
    query_embedding = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results

def search_google(query):
    """Search Google using DuckDuckGo (FREE!)"""
    try:
        ddgs = DDGS()
        results = ddgs.text(query, max_results=3)
        return results
    except Exception as e:
        print(f"Google search error: {e}")
        return []

def get_smart_answer(question, context, google_results=None):
    """Generate short, smart answers"""
    
    question = question.lower()
    context_lower = context.lower()
    
    # ABOUT MAHMOOD GROUP
    if any(word in question for word in ['who are you', 'what is you', 'introduction', 'about yourself']):
        return "I'm the Mahmood Group AI Assistant! I can answer questions about the company, its businesses, products, and services."
    
    if any(word in question for word in ['what is mahmood group', 'tell me about mahmood', 'about company']):
        return """**Mahmood Group** is a multi-faceted business empire with strong core values to serve, innovate, and lead.

They focus on automation, advancement, consistency, and credibility while creating shared value for society."""
    
    # PRODUCTS & SERVICES
    if any(word in question for word in ['product', 'service', 'what do you sell', 'offer']):
        return """**Mahmood Group Businesses:**

- **Leather** - Khawaja Tanneries
- **Apparel** - MG Apparel (85% women workforce)
- **Textile** - Cotton farming to fabric
- **Food** - MG Agri Foods / Passion Foods
- **Restaurants** - Food chain franchises
- **Power** - Largest private solar energy producer
- **Trading** - PSX blue chips
- **Real Estate** - Roomi Enterprises
- **Retail** - FOOTLIB (12 stores in Pakistan)"""
    
    # CAREERS / JOBS
    if any(word in question for word in ['career', 'job', 'vacancy', 'hiring', 'employment', 'work']):
        if google_results:
            google_info = "\n\n**From Google Search:**\n"
            for result in google_results:
                google_info += f"• {result.get('title', '')}: {result.get('href', '')}\n"
            return "I don't have specific career information on the Mahmood Group website, but here's what I found online:" + google_info
        return "I don't have specific career information in my knowledge base. Please visit the Mahmood Group website or contact them directly for career opportunities."
    
    # CONTACT
    if any(word in question for word in ['contact', 'phone', 'email', 'address', 'call']):
        return """**Contact Mahmood Group:**

- **Phone:** 92 61 111-181-181
- **Phone 2:** 92 61 4511262, 92 61 4549711
- **Email:** info@mahmoodgroup.com
- **Website:** www.mahmoodgroup.com"""
    
    # ESTABLISHED / HISTORY
    if any(word in question for word in ['when', 'established', 'founded', 'history', 'started', 'year']):
        return """**Mahmood Group Timeline:**

- **Late 1990s:** Diversified into Real Estate
- **2017:** Acquired FOOTLIB brand
- **Present:** Operating 12 FOOTLIB stores across Pakistan"""
    
    # EMPLOYEES / WORKFORCE
    if any(word in question for word in ['employee', 'staff', 'how many people', 'workforce']):
        return "I don't have specific employee count information. However, MG Apparel has an 85% women workforce."
    
    # LOCATION
    if any(word in question for word in ['where', 'location', 'address', 'head office']):
        return "For location information, please contact Mahmood Group directly at 92 61 111-181-181."
    
    # DEFAULT - Show relevant info
    return context[:600] + "..." if len(context) > 600 else context

# Streamlit UI
st.set_page_config(page_title="Mahmood Group Chatbot", page_icon="🤖", layout="wide")

st.title("🤖 Mahmood Group Assistant")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("💬 Ask About")
    st.markdown("- What is Mahmood Group?")
    st.markdown("- What products do you offer?")
    st.markdown("- How can I contact you?")
    st.markdown("- When were you established?")
    st.markdown("---")
    st.info("🔍 If info is missing, I'll search Google!")

# Initialize
try:
    embedding_model, collection = init_chatbot()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

# Chat history
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "source" in message and message["source"]:
            st.caption(f"📚 Source: {message['source']}")

# Chat input
if prompt := st.chat_input("Ask about Mahmood Group..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching..."):
            # Step 1: Search knowledge base
            results = search_knowledge_base(prompt, embedding_model, collection)
            
            google_results = None
            found_in_website = False
            
            if results['documents'] and len(results['documents'][0]) > 0:
                context = "\n\n".join(results['documents'][0])
                source = results['metadatas'][0][0]['source']
                found_in_website = True
            else:
                context = ""
                source = None
            
            # Step 2: If not found in website, search Google
            if not found_in_website or len(context) < 100:
                with st.spinner("🌐 Searching Google..."):
                    google_results = search_google(prompt + " Mahmood Group")
            
            # Step 3: Generate answer
            answer = get_smart_answer(prompt, context, google_results)
            
            # Add Google sources if used
            if google_results and not found_in_website:
                answer += "\n\n**From Google Search:**\n"
                for i, result in enumerate(google_results[:3], 1):
                    title = result.get('title', '')
                    link = result.get('href', '')
                    answer += f"{i}. [{title}]({link})\n"
                source = "Google Search"
            
            st.markdown(answer)
            
            if source:
                st.caption(f"📚 Source: {source}")
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "source": source
            })