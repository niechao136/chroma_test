"""
Chroma 向量数据库集成模块
"""
import os
import chromadb
from chromadb.config import Settings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from typing import List, Dict, Any
import hashlib
from dotenv import load_dotenv
from pathlib import Path


# 加载环境变量
load_dotenv()


class VectorDatabase:
    """向量数据库管理类"""
    
    def __init__(self, persist_directory: Path):
        """初始化向量数据库"""
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        
        # 初始化 Chroma 客户端
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # 初始化 Google Gemini Embedding API 客户端
        api_key = os.getenv('EMBEDDING_API_KEY')
        model = os.getenv('EMBEDDING_MODEL', 'gemini-embedding-2-preview')
        
        # 设置代理
        proxy = os.getenv('AI_HTTP_PROXY')
        
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY 环境变量未设置")
        
        self.embedding_model = model
        self.embedding = GoogleGenerativeAIEmbeddings(
            model=model,
            api_key=api_key, # type: ignore
            client_args=None if not proxy else {"proxy": proxy}  # 代理通过环境变量设置
        )
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            metadata={"description": "知识库文档集合"}
        )
    
    def _generate_embeddings(self, texts: List[str]) -> list:
        """使用 Google Gemini API 生成嵌入向量"""
        try:
            response = self.embedding.embed_documents(
                texts=texts
            )
            # 确保返回正确的类型
            result: list = []
            for item in response:
                embedding = item
                if isinstance(embedding, list):
                    result.append(list(map(float, embedding)))
                else:
                    result.append([])
            return result
        except Exception as e:
            print(f"生成嵌入向量错误: {str(e)}")
            raise
    
    def _generate_document_id(self, file_path: str) -> str:
        """为文档生成唯一 ID"""
        # 使用文件路径的哈希值作为 ID
        return hashlib.md5(file_path.encode('utf-8')).hexdigest()
    
    def _chunk_document(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """将文档分割成小块"""
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if overlap >= chunk_size:
            raise ValueError("overlap 必须小于 chunk_size")

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # 已到末尾，退出，避免回退死循环
            if end == text_length:
                break

            start = end - overlap

        return chunks
    
    def add_document(self, file_path: str, text: str, metadata: Dict[str, Any] | None = None) -> bool:
        """添加文档到向量数据库"""
        try:
            doc_id = self._generate_document_id(file_path)
            
            # 检查文档是否已存在
            existing_docs = self.collection.get(
                where={"document_id": doc_id}
            )
            
            if existing_docs['ids']:
                # 文档已存在，先删除
                self.collection.delete(
                    where={"document_id": doc_id}
                )
            
            # 分割文档
            chunks = self._chunk_document(text)
            
            if not chunks:
                return False
            
            # 生成嵌入向量
            embeddings = self._generate_embeddings(chunks)
            
            # 准备元数据
            ids = []
            metadatas = []
            
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{i}"
                ids.append(chunk_id)
                
                chunk_metadata = {
                    "document_id": doc_id,
                    "chunk_index": i,
                    "file_name": os.path.basename(file_path),
                    "file_path": file_path,
                    "total_chunks": len(chunks)
                }
                
                if metadata:
                    chunk_metadata.update(metadata)
                
                metadatas.append(chunk_metadata)
            
            # 添加到集合
            self.collection.add(
                ids=ids,
                embeddings=[list(map(float, emb)) for emb in embeddings],
                documents=chunks,
                metadatas=metadatas
            )
            
            return True
            
        except Exception as e:
            print(f"添加文档错误: {str(e)}")
            return False
    
    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """在向量数据库中搜索"""
        try:
            # 生成查询向量
            query_embedding = self._generate_embeddings([query])
            
            # 搜索
            results = self.collection.query(
                query_embeddings=[list(map(float, emb)) for emb in query_embedding],
                n_results=n_results
            )
            
            # 格式化结果
            formatted_results = []
            for i in range(len(results['ids'][0])):
                documents = results['documents'] or []
                metadatas = results['metadatas'] or []
                distances = results['distances'] or []
                result = {
                    'id': results['ids'][0][i],
                    'document': documents[0][i] if documents else None,
                    'metadata': metadatas[0][i] if metadatas else None,
                    'distance': distances[0][i] if distances else None
                }
                formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            print(f"搜索错误: {str(e)}")
            return []
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """获取所有文档"""
        try:
            results = self.collection.get()
            
            # 按文档 ID 分组
            documents = {}
            for i, doc_id in enumerate(results['ids']):
                metadatas = results['metadatas'] or []
                document = results['documents'] or []
                metadata = metadatas[i] if metadatas else {}
                document_id = metadata.get('document_id')
                
                if not document_id:
                    continue
                
                if document_id not in documents:
                    documents[document_id] = {
                        'document_id': document_id,
                        'file_name': metadata.get('file_name'),
                        'file_path': metadata.get('file_path'),
                        'total_chunks': metadata.get('total_chunks', 0),
                        'chunks': []
                    }
                
                documents[document_id]['chunks'].append({
                    'chunk_id': doc_id,
                    'chunk_index': metadata.get('chunk_index'),
                    'content': document[i] if document else None
                })
            
            return list(documents.values())
            
        except Exception as e:
            print(f"获取文档错误: {str(e)}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """删除文档"""
        try:
            self.collection.delete(
                where={"document_id": document_id}
            )
            return True
        except Exception as e:
            print(f"删除文档错误: {str(e)}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息"""
        try:
            total_chunks = self.collection.count()
            documents = self.get_all_documents()
            
            return {
                'total_documents': len(documents),
                'total_chunks': total_chunks,
                'documents': documents
            }
        except Exception as e:
            print(f"获取统计信息错误: {str(e)}")
            return {
                'total_documents': 0,
                'total_chunks': 0,
                'documents': []
            }
    
    def reset_database(self) -> bool:
        """重置数据库"""
        try:
            self.client.reset()
            self.collection = self.client.get_or_create_collection(
                name="knowledge_base",
                metadata={"description": "知识库文档集合"}
            )
            return True
        except Exception as e:
            print(f"重置数据库错误: {str(e)}")
            return False