import asyncio
import sys
from pathlib import Path
from dotenv import load_dotenv
from clients import get_supabase_client, get_embedding_client
from tools import get_embedding

# Load environment variables
project_root = Path(__file__).resolve().parent
dotenv_path = project_root / '.env'
load_dotenv(dotenv_path, override=True)

async def inspect_rag(question: str):
    """Show raw RAG results without synthesis"""
    
    supabase = get_supabase_client()
    embedding_client = get_embedding_client()
    
    print(f"\n{'='*80}")
    print(f"QUESTION: {question}")
    print(f"{'='*80}\n")
    
    # Get embedding
    query_embedding = await get_embedding(question, embedding_client)
    
    # Query Supabase directly
    result = supabase.rpc(
        'match_documents',
        {
            'query_embedding': query_embedding,
            'match_count': 25
        }
    ).execute()
    
    if not result.data:
        print("❌ NO RESULTS FOUND\n")
        return
    
    # Show stats
    print(f"📊 STATISTICS:")
    print(f"   Total chunks: {len(result.data)}")
    
    similarities = [doc.get('similarity', 0) for doc in result.data]
    print(f"   Best similarity: {max(similarities):.3f}")
    print(f"   Worst similarity: {min(similarities):.3f}")
    print(f"   Average: {sum(similarities)/len(similarities):.3f}")
    
    total_chars = sum(len(doc.get('content', '')) for doc in result.data)
    print(f"   Total characters: {total_chars:,}")
    print(f"\n{'='*80}\n")
    
    # Show each chunk
    for i, doc in enumerate(result.data, 1):
        similarity = doc.get('similarity', 'N/A')
        metadata = doc.get('metadata', {})
        content = doc.get('content', '')
        
        print(f"CHUNK #{i}")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"📄 Source: {metadata.get('file_title', 'Unknown')}")
        print(f"🔗 URL: {metadata.get('file_url', 'N/A')}")
        print(f"📊 Similarity: {similarity}")
        print(f"📏 Length: {len(content)} chars")
        print(f"\n💬 CONTENT:")
        print(content[:500])  # First 500 chars
        if len(content) > 500:
            print(f"... [+{len(content)-500} more chars]")
        print(f"\n{'='*80}\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag_inspector.py 'Your question'")
        sys.exit(1)
    
    question = " ".join(sys.argv[1:])
    asyncio.run(inspect_rag(question))
