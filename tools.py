import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from langchain_community.document_loaders import UnstructuredPDFLoader 
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata
vectorstore= None #global vector store 

def load_and_embed_documents(directory):
    global vectorstore
    directory = directory.strip()
    print(f"\n> Loading documents from {directory} with advanced table extraction...")
    
    all_docs = []
    # ** THE FIX IS HERE **
    # Loop through every file in the provided directory
    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            # Construct the full path to the file
            file_path = os.path.join(directory, filename)
            print(f"  - Processing file: {filename}")
            
            # Load each file individually
            loader = UnstructuredPDFLoader(file_path, mode="elements", strategy="hi_res")
            docs = loader.load()
            all_docs.extend(docs) # Add the loaded elements to our main list

    if not all_docs:
        return "No PDF documents found in the specified directory."

    # Now, process the loaded documents to format tables correctly
    for doc in all_docs:
        if doc.metadata.get('category') == 'Table':
            table_html = doc.metadata.get('text_as_html', '')
            if table_html:
                doc.page_content = f"The following is a table from the document:\n\n{table_html}"
                
    print(f"> Filtering complex metadata from {len(all_docs)} document elements...")
    all_docs_filtered = filter_complex_metadata(all_docs)
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    vectorstore = Chroma.from_documents(documents=all_docs_filtered, embedding=embeddings)
    
    return f"Success! {len(all_docs)} document elements were loaded and indexed."
    

def query_patient_info(question):
    global vectorstore
    if vectorstore is None:
        return "Error: Documents have not been loaded yet"
    print(f"\n> Querying the database for: '{question}'")
    retriever=vectorstore.as_retriever(search_type="similarity",search_kwargs={"k":3})
    results=retriever.get_relevant_documents(question)
    
    if not results:
        return "No relevant information found"
    return "\n---\n".join([doc.page_content for doc in results])
    