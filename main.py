import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.schema import Document
from langchain.prompts import PromptTemplate

load_dotenv()

class RAGWithChromaAndWeb:
    def __init__(self, collection_name="fan-pages"):
        """Initialize RAG system with Chroma DB"""
        # Initialize Gemini LLM
        self.llm = GoogleGenerativeAI(
            model="gemini-pro",
            temperature=0.7
        )
        
        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001"
        )
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # Chroma database settings
        self.collection_name = collection_name
        self.persist_directory = "./chroma_db"
        self.vectorstore = None
        self.qa_chain = None
    
    def load_from_web(self, url):
        """Load content from a single FAQ/web page"""
        try:
            print(f"  📄 Loading: {url}")
            response = requests.get(url)
            response.raise_for_status()
            response.encoding = 'utf-8'
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(['script', 'style']):
                script.decompose()
            
            # Extract text
            text = soup.get_text(separator=' ', strip=True)
            
            # Clean the text
            text = ' '.join(text.split())
            
            if len(text) > 100:  # Only keep if meaningful content
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": url,
                        "title": soup.title.string if soup.title else "No title"
                    }
                )
                return [doc]
            return []
        
        except Exception as e:
            print(f"  ⚠️ Error loading FAQ from {url}: {str(e)}")
            return []
    
    def load_documents(self, file_paths=None, web_urls=None):
        """Load documents from files and/or web FAQ pages"""
        docs = []
        
        # Load from files
        if file_paths:
            print("\n📁 Loading documents from files...")
            for path in file_paths:
                try:
                    if path.endswith('.pdf'):
                        loader = PyPDFLoader(path)
                    else:
                        loader = TextLoader(path, encoding='utf-8')
                    docs.extend(loader.load())
                except FileNotFoundError:
                    print(f"  ⚠️ File not found: {path}")
        
        # Load from web FAQ pages
        if web_urls:
            print("\n🌐 Loading FAQ pages from web...")
            for url in web_urls:
                docs.extend(self.load_from_web(url))
        
        return docs
    
    def create_vectorstore(self, documents):
        """Create Chroma vectorstore with documents"""
        if not documents:
            raise ValueError("No documents provided")
        
        print(f"\n📊 Processing {len(documents)} documents...")
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        print(f"  ✓ Split into {len(splits)} chunks")
        
        # Create or get Chroma vectorstore
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory
        )
        
        print(f"  ✓ Stored in Chroma DB: {self.collection_name}")
        return len(splits)
    
    def load_existing_vectorstore(self):
        """Load existing Chroma vectorstore"""
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
            print(f"✓ Loaded existing Chroma collection: {self.collection_name}")
            return True
        except Exception as e:
            print(f"⚠️ Could not load existing vectorstore: {e}")
            return False
    
    def add_documents_to_vectorstore(self, documents):
        """Add documents to existing vectorstore"""
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        
        self.vectorstore.add_documents(splits)
        print(f"✓ Added {len(splits)} chunks to vectorstore")
    
    def create_qa_chain(self):
        """Create conversational retrieval chain"""
        if not self.vectorstore:
            raise ValueError("Vectorstore not created")
        
        prompt_template = """You are a helpful assistant with knowledge about fan pages and related content.
Use the provided context and chat history to answer questions accurately.

Context from fan pages:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "chat_history", "question"]
        )
        
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            ),
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": PROMPT}
        )
        print("✓ QA chain created successfully")
    
    def ask(self, question):
        """Ask a question"""
        if not self.qa_chain:
            raise ValueError("QA chain not initialized")
        
        result = self.qa_chain({"question": question})
        return {
            "answer": result["answer"],
            "sources": result["source_documents"]
        }
    
    def get_collection_info(self):
        """Get info about current collection"""
        if self.vectorstore:
            try:
                count = self.vectorstore._collection.count()
                return {"collection": self.collection_name, "documents": count}
            except:
                return {"collection": self.collection_name, "status": "loaded"}
        return None
    
    def clear_history(self):
        """Clear conversation history"""
        self.memory.clear()
        print("✓ Conversation history cleared")


def main():
    print("=" * 70)
    print("RAG System with Chroma DB and Web Retrieval for Fan Pages")
    print("=" * 70)
    
    rag = RAGWithChromaAndWeb(collection_name="fan-pages")
    
    # Try to load existing vectorstore
    load_existing = rag.load_existing_vectorstore()
    
    # Check if vectorstore is empty
    if load_existing:
        info = rag.get_collection_info()
        if info and info.get('documents', 0) == 0:
            print("\n⚠️  Collection exists but is empty. Adding documents...\n")
            load_existing = False
    
    if not load_existing:
        print("\n1️⃣  Enter file paths (comma-separated, or press Enter to skip):")
        print("   Example: docs/file1.txt, docs/file2.pdf")
        file_input = input("> ").strip()
        file_paths = [p.strip() for p in file_input.split(',')] if file_input else None
        
        print("\n2️⃣  Enter website URLs to scrape (comma-separated, or press Enter to skip):")
        print("   Example: https://example-fanpage.com, https://another-site.com")
        url_input = input("> ").strip()
        web_urls = [u.strip() for u in url_input.split(',')] if url_input else None
        
        if not file_paths and not web_urls:
            print("❌ No sources provided!")
            return
        
        try:
            documents = rag.load_documents(file_paths, web_urls)
            print(f"\n✓ Total documents loaded: {len(documents)}")
            
            rag.create_vectorstore(documents)
            rag.create_qa_chain()
        
        except Exception as e:
            print(f"❌ Error: {e}")
            return
    else:
        rag.create_qa_chain()
    
    # Show collection info
    info = rag.get_collection_info()
    if info:
        print(f"\n📚 Collection: {info.get('collection')} | Documents: {info.get('documents', 'N/A')}")
    
    print("\n" + "=" * 70)
    print("Ready! Ask questions about the fan pages")
    print("Commands: 'quit' (exit), 'clear' (clear history), 'add' (add more docs)")
    print("=" * 70)
    
    # Interactive loop
    while True:
        question = input("\n🤔 Question: ").strip()
        
        if question.lower() == 'quit':
            print("\n👋 Goodbye!")
            break
        
        if question.lower() == 'clear':
            rag.clear_history()
            continue
        
        if question.lower() == 'add':
            print("\nAdd more documents:")
            file_input = input("File paths (or Enter to skip): ").strip()
            url_input = input("URLs (or Enter to skip): ").strip()
            
            files = [p.strip() for p in file_input.split(',')] if file_input else None
            urls = [u.strip() for u in url_input.split(',')] if url_input else None
            
            if files or urls:
                new_docs = rag.load_documents(files, urls)
                rag.add_documents_to_vectorstore(new_docs)
            continue
        
        if not question:
            continue
        
        try:
            result = rag.ask(question)
            print(f"\n💡 Answer: {result['answer']}")
            
            show = input("\nShow sources? (y/n): ").strip().lower()
            if show == 'y':
                print("\n📚 Sources:")
                for i, doc in enumerate(result['sources'], 1):
                    source = doc.metadata.get('source', 'Unknown')
                    print(f"\n{i}. Source: {source}")
                    print(f"   {doc.page_content[:250]}...")
        
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()