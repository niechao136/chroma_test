"""
基于 Chroma 的知识库管理系统
支持文档上传、解析、向量化存储和语义搜索
"""
import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from document_parser import DocumentParser
from vector_database import VectorDatabase
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


app = Flask(__name__)
CORS(app)


FILE_PATH = Path(__file__).resolve()
ROOT_DIR = FILE_PATH.parent
DATA_DEV = ROOT_DIR / 'data'
DATA_DIR = Path(os.getenv('DATA_DIR', DATA_DEV))

# 配置
ALLOWED_EXTENSIONS = {'pdf', 'txt', 'docx', 'doc'}

app.config['DATA_DIR'] = DATA_DIR
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# 确保目录存在
os.makedirs(DATA_DIR, exist_ok=True)

# 初始化组件
document_parser = DocumentParser()
vector_db = VectorDatabase(persist_directory=DATA_DIR)


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    if not filename:
        return False
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """返回主页面"""
    return send_from_directory('.', 'index.html')


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """上传文件并处理"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有文件'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        if file and file.filename and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['DATA_DIR'], filename)
            file.save(filepath)
            
            # 解析文档
            try:
                text = document_parser.parse_document(filepath)
                
                # 添加到向量数据库
                success = vector_db.add_document(
                    filepath, 
                    text,
                    metadata={
                        'upload_time': str(os.path.getmtime(filepath)),
                        'file_size': os.path.getsize(filepath)
                    }
                )
                
                if success:
                    return jsonify({
                        'success': True,
                        'message': f'文件 {filename} 上传并处理成功',
                        'filename': filename,
                        'text_length': len(text)
                    })
                else:
                    return jsonify({'error': '文档处理失败'}), 500
                    
            except Exception as e:
                return jsonify({'error': f'文档解析错误: {str(e)}'}), 500
        
        return jsonify({'error': '不支持的文件格式'}), 400
        
    except Exception as e:
        return jsonify({'error': f'上传错误: {str(e)}'}), 500


@app.route('/api/search', methods=['POST'])
def search():
    """搜索文档"""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': '缺少查询参数'}), 400
        
        query = data['query']
        n_results = data.get('n_results', 5)
        
        results = vector_db.search(query, n_results)
        
        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
        
    except Exception as e:
        return jsonify({'error': f'搜索错误: {str(e)}'}), 500


@app.route('/api/documents', methods=['GET'])
def get_documents():
    """获取所有文档"""
    try:
        stats = vector_db.get_stats()
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': f'获取文档错误: {str(e)}'}), 500


@app.route('/api/document/<document_id>', methods=['DELETE'])
def delete_document(document_id):
    """删除文档"""
    try:
        success = vector_db.delete_document(document_id)
        
        if success:
            return jsonify({
                'success': True,
                'message': f'文档 {document_id} 删除成功'
            })
        else:
            return jsonify({'error': '删除失败'}), 500
            
    except Exception as e:
        return jsonify({'error': f'删除错误: {str(e)}'}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """获取统计信息"""
    try:
        stats = vector_db.get_stats()
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': f'获取统计信息错误: {str(e)}'}), 500


@app.route('/api/reset', methods=['POST'])
def reset_database():
    """重置数据库"""
    try:
        success = vector_db.reset_database()
        
        if success:
            return jsonify({
                'success': True,
                'message': '数据库重置成功'
            })
        else:
            return jsonify({'error': '重置失败'}), 500
            
    except Exception as e:
        return jsonify({'error': f'重置错误: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
