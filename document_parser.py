"""
文档解析模块
支持解析 PDF、TXT、DOCX 等格式的文档
"""
import os
from typing import List, Dict
import pypdf
from docx import Document


class DocumentParser:
    """文档解析器类"""
    
    @staticmethod
    def parse_pdf(file_path: str) -> str:
        """解析 PDF 文件"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            raise Exception(f"PDF 解析错误: {str(e)}")
        return text
    
    @staticmethod
    def parse_txt(file_path: str) -> str:
        """解析 TXT 文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                with open(file_path, 'r', encoding='gbk') as file:
                    return file.read()
            except Exception as e:
                raise Exception(f"TXT 解析错误: {str(e)}")
        except Exception as e:
            raise Exception(f"TXT 解析错误: {str(e)}")
    
    @staticmethod
    def parse_docx(file_path: str) -> str:
        """解析 DOCX 文件"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            raise Exception(f"DOCX 解析错误: {str(e)}")
    
    @classmethod
    def parse_document(cls, file_path: str) -> str:
        """根据文件扩展名自动选择解析方法"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension == '.pdf':
            return cls.parse_pdf(file_path)
        elif file_extension == '.txt':
            return cls.parse_txt(file_path)
        elif file_extension in ['.docx', '.doc']:
            return cls.parse_docx(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {file_extension}")
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """将文本分割成小块"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            if end > text_length:
                end = text_length
            
            chunk = text[start:end]
            chunks.append(chunk)
            
            start = end - overlap
        
        return chunks