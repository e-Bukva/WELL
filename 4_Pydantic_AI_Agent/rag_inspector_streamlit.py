import streamlit as st
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from clients import get_supabase_client, get_embedding_client
from tools import get_embedding

# Load environment variables
project_root = Path(__file__).resolve().parent
dotenv_path = project_root / '.env'
load_dotenv(dotenv_path, override=True)

async def inspect_rag_async(question: str):
    """Show raw RAG results without synthesis - async version for Streamlit"""
    
    supabase = get_supabase_client()
    embedding_client = get_embedding_client()
    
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
        return None, "❌ NO RESULTS FOUND"
    
    # Calculate stats
    similarities = [doc.get('similarity', 0) for doc in result.data]
    total_chars = sum(len(doc.get('content', '')) for doc in result.data)
    
    stats = {
        'total_chunks': len(result.data),
        'best_similarity': max(similarities),
        'worst_similarity': min(similarities),
        'avg_similarity': sum(similarities) / len(similarities),
        'total_chars': total_chars
    }
    
    return result.data, stats

def main():
    st.set_page_config(page_title="RAG Inspector", page_icon="🔍", layout="wide")
    st.title("🔍 RAG Inspector")
    st.markdown("Инспекция результатов поиска по базе знаний без синтеза")
    
    # Input section
    with st.container():
        question = st.text_input(
            "Введите ваш вопрос:",
            placeholder="Например: Что такое паттерны проектирования?",
            key="rag_question"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            inspect_button = st.button("🔍 Инспектировать", type="primary", use_container_width=True)
    
    if inspect_button and question:
        with st.spinner("Поиск релевантных документов..."):
            # Run async function
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                chunks, stats_or_error = loop.run_until_complete(inspect_rag_async(question))
            except Exception as e:
                st.error(f"❌ Ошибка при выполнении запроса: {str(e)}")
                st.info("💡 Убедитесь, что файл .env настроен правильно и содержит SUPABASE_URL и SUPABASE_SERVICE_KEY")
                return
            finally:
                loop.close()
        
        if chunks is None:
            st.error(stats_or_error)
            return
        
        stats = stats_or_error
        
        # Display question
        st.markdown("---")
        st.markdown(f"### 📝 Вопрос: _{question}_")
        
        # Display statistics
        st.markdown("### 📊 Статистика")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Всего чанков", stats['total_chunks'])
        with col2:
            st.metric("Лучшая схожесть", f"{stats['best_similarity']:.3f}")
        with col3:
            st.metric("Худшая схожесть", f"{stats['worst_similarity']:.3f}")
        with col4:
            st.metric("Средняя схожесть", f"{stats['avg_similarity']:.3f}")
        
        st.metric("Всего символов", f"{stats['total_chars']:,}")
        
        st.markdown("---")
        
        # Display chunks
        st.markdown("### 📄 Найденные чанки")
        
        for i, doc in enumerate(chunks, 1):
            similarity = doc.get('similarity', 'N/A')
            metadata = doc.get('metadata', {})
            content = doc.get('content', '')
            
            # Format similarity for display
            try:
                similarity_val = float(similarity)
                similarity_color = (
                    "🟢" if similarity_val >= 0.7 else
                    "🟡" if similarity_val >= 0.5 else
                    "🔴"
                )
                similarity_display = f"{similarity_color} {similarity_val:.3f}"
            except (TypeError, ValueError):
                similarity_display = f"❓ {similarity}"
            
            with st.expander(
                f"Чанк #{i}: {metadata.get('file_title', 'Unknown')} | Схожесть: {similarity_display}",
                expanded=(i == 1)  # Expand first chunk by default
            ):
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown(f"**📄 Источник:** {metadata.get('file_title', 'Unknown')}")
                    st.markdown(f"**🔗 URL:** {metadata.get('file_url', 'N/A')}")
                    st.markdown(f"**📊 Схожесть:** {similarity_display}")
                    st.markdown(f"**📏 Длина:** {len(content):,} символов")
                
                with col2:
                    # Similarity bar
                    try:
                        similarity_val = float(similarity)
                        st.progress(similarity_val, text=f"Схожесть: {similarity_val:.1%}")
                    except (TypeError, ValueError):
                        st.info("Схожесть недоступна")
                
                st.markdown("**💬 Содержимое:**")
                st.text_area(
                    f"Content_{i}",
                    value=content,
                    height=200,
                    label_visibility="collapsed",
                    disabled=True
                )
                
                # Show full content option
                if len(content) > 500:
                    st.caption(f"Показано {len(content):,} символов (полный текст)")
        
        st.markdown("---")
        st.success(f"✅ Найдено {stats['total_chunks']} релевантных чанков")

if __name__ == "__main__":
    main()
