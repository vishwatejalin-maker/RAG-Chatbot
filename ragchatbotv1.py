import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
from pinecone import Pinecone, ServerlessSpec



openai_api_key   = open("API_KEY.txt",     "r").read().strip()
pinecone_api_key = open("PINECONE_KEY.txt","r").read().strip()


os.environ["PINECONE_API_KEY"] = pinecone_api_key
os.environ["OPENAI_API_KEY"]   = openai_api_key

INDEX_NAME = "langchainvector"


pdf_folder = "documents/"

if not os.path.exists(pdf_folder):
    os.makedirs(pdf_folder)
    print(f" Folder '{pdf_folder}' was missing — created it!")
    print(f"   Please add PDF files inside '{pdf_folder}' and run again.")
    exit()

pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith('.pdf')]
print(f" PDFs found in folder: {pdf_files}")

if len(pdf_files) == 0:
    print(f" No PDF files in '{pdf_folder}'!")
    print(f"   Add your PDF files there and run again.")
    exit()

def read_doc(directory):
    loader    = PyPDFDirectoryLoader(directory)
    documents = loader.load()
    return documents

docs = read_doc(pdf_folder)
print(f" Total pages loaded: {len(docs)}")



# STEP 2 — Split into chunks

def chunk_data(docs, chunk_size=800, chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size    = chunk_size,
        chunk_overlap = chunk_overlap
    )
    doc = text_splitter.split_documents(docs)
    return doc

documents = chunk_data(docs=docs)
print(f"Total chunks created: {len(documents)}")



# STEP 3 — Embeddings

embeddings = OpenAIEmbeddings(api_key=openai_api_key)
test_vector = embeddings.embed_query("How are you?")
print(f" Embedding dimension: {len(test_vector)}") # 1536 is the embedding dimension



# STEP 4 — Pinecone Setup

pc = Pinecone(api_key=pinecone_api_key)

existing_indexes = [i.name for i in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"Creating index: {INDEX_NAME}")
    pc.create_index(
        name      = INDEX_NAME,
        dimension = 1536,
        metric    = "cosine",
        spec      = ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print(f" Index '{INDEX_NAME}' created!")
else:
    print(f" Index '{INDEX_NAME}' already exists!")



# STEP 5 — Store in Pinecone
# Fix 2 — Pass api key directly to PineconeVectorStore

index = PineconeVectorStore.from_documents(
    documents  = documents,
    embedding  = embeddings,
    index_name = INDEX_NAME,
    pinecone_api_key = pinecone_api_key   #  pass directly here
)
print(f" {len(documents)} chunks stored in Pinecone!")



# STEP 6 — Similarity Search

def retrieve_query(query, k=3):
    matching_results = index.similarity_search(query, k=k)
    return matching_results

results = retrieve_query("agriculture target")
print(f"\n Found {len(results)} matching chunks")



#STEP 7 — LLM + QA Chain

llm = ChatOpenAI(
    api_key     = openai_api_key,
    model_name  = "gpt-3.5-turbo",
    temperature = 0.5
)

qa_chain = RetrievalQA.from_chain_type(
    llm       = llm,
    chain_type= "stuff",
    retriever = index.as_retriever(search_kwargs={"k": 3}),
    return_source_documents = True
)
print(" QA Chain ready!")



# STEP 8 — Ask Questions

def retrieve_answers(query):
    print(f"\n Question: {query}")
    response = qa_chain.invoke({"query": query})
    answer   = response["result"]
    sources  = response["source_documents"]
    print(f"\n Answer: {answer}")
    print(f"\n Sources: {len(sources)} chunks used")
    return answer


retrieve_answers("How much the agriculture target will be increased by how many crore?")
retrieve_answers("What are the main highlights of the budget?")
retrieve_answers("What are the scemes for inclusive development?")
retrieve_answers("What are the priorities of the budget?")
