# Museum Chat API with RAG System

智能博物馆问答系统，集成了RAG (Retrieval-Augmented Generation) 功能，支持多用户群体和知识库增强回答。

## 🎯 核心功能

- **RAG增强回答**: 基于知识库的准确回答
- **用户群体适配**: 儿童、学生、成人、专家不同回答风格
- **多语言支持**: 中文、德语、英语、法语、西班牙语
- **流式回答**: 实时响应体验
- **本地部署**: 完全离线运行

## 🚀 快速开始

### 使用UV环境管理 (推荐)

```bash
# 进入项目目录
cd museum-chat-rag

# 运行系统
uv run python app.py

# 测试系统
uv run python test_integrated_system.py
```

### 直接运行

```bash
# 进入项目目录
cd museum-chat-rag

# 安装依赖
pip install -r requirements.txt

# 运行系统
python app.py
```

## 👥 用户群体

| 群体 | 目标受众 | 回答风格 | 复杂度 |
|------|----------|----------|--------|
| **children** | 6-12岁 | 简单有趣，使用类比 | 基础 |
| **students** | 13-18岁 | 教育性，适度技术 | 中级 |
| **adults** | 19+岁 | 专业简洁 | 中级 |
| **experts** | 专业人士 | 技术精确 | 高级 |

## 🔧 API使用

### 流式聊天 (端口8000)

```bash
curl -X POST "http://localhost:8000/chat/stream" \
  -H "Content-Type: application/json" \
  -H "Authorization: your_api_key" \
  -d '{
    "messages": [{"role": "user", "content": "机器人如何工作？"}],
    "stream": true,
    "audience_profile": "children",
    "use_rag": true
  }'
```

### 健康检查

```bash
# 系统健康状态
curl http://localhost:8000/health

# RAG系统状态
curl -H "Authorization: your_api_key" http://localhost:8000/rag/status
```

## 📊 回答示例

**问题**: "机器人如何导航？"

### Children (儿童)
> "哇！机器人有超级神奇的眼睛和耳朵！它用传感器来'看'周围的东西，就像你用眼睛看路一样。"

### Adults (成人)
> "机器人使用先进的传感器系统进行导航。LiDAR传感器提供360度环境扫描，RGB-D摄像头识别访客和障碍物。"

### Experts (专家)
> "机器人采用多传感器融合SLAM技术。主要传感器包括：2D/3D LiDAR用于环境扫描，RGB-D摄像头提供视觉里程计，IMU传感器提供姿态数据。"

## 🛠️ 环境管理

### UV环境 (推荐)

```bash
# 添加依赖
uv add package_name

# 运行应用
uv run python app.py

# 查看依赖
uv pip list

# 更新依赖
uv sync --upgrade
```

### 传统方式

```bash
# 安装依赖
pip install -r requirements.txt

# 运行应用
python app.py
```

## 📁 项目结构

```
sensorium_plus/
├── museum-chat-rag/                    # 主项目目录 (UV管理)
│   ├── app.py                         # 集成RAG的主应用
│   ├── test_integrated_system.py      # 系统测试脚本
│   ├── museum_documents/              # 博物馆知识库文档
│   ├── few_shot_*.json               # 用户群体示例
│   ├── pyproject.toml                # UV项目配置
│   ├── uv.lock                       # 依赖锁定文件
│   └── .venv/                        # UV虚拟环境
├── few_shot_*.json                    # 用户群体示例 (根目录备份)
├── museum_documents/                  # 博物馆知识库文档 (根目录备份)
└── README.md                         # 本文档
```

## 🔍 系统特性

### 集成功能

- ✅ **原有功能**: 流式聊天、用户profile、few-shot学习
- ✅ **RAG功能**: 向量搜索、交叉编码器重排、知识库增强
- ✅ **统一API**: 单一系统，功能完整
- ✅ **向后兼容**: 保持原有API接口

### 新增参数

```json
{
  "messages": [...],
  "stream": true,
  "audience_profile": "children",
  "use_rag": true        // 新增：启用RAG
}
```

## 📈 性能优势

| 功能 | 原系统 | 集成RAG系统 |
|------|--------|-------------|
| **准确性** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **上下文感知** | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **技术深度** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **来源可靠性** | ⭐⭐ | ⭐⭐⭐⭐⭐ |

## 🎯 使用场景

### 博物馆访客
- **儿童**: 有趣简单的科学解释
- **学生**: 教育性内容，适度技术术语
- **成人**: 专业简洁的解释
- **专家**: 技术精确的专业术语

### 博物馆工作人员
- **策展人**: 准确、来源可验证的信息
- **教育者**: 适合不同年龄的内容
- **技术人员**: 详细的技术规格

## 🔄 部署选项

### 开发环境

```bash
# 使用UV (推荐)
cd museum-chat-rag
uv run python app.py

# 传统方式
cd museum-chat-rag
python app.py
```

### 生产环境

```bash
# 使用UV (推荐)
cd museum-chat-rag
uv run python app.py

# 后台运行
cd museum-chat-rag
nohup uv run python app.py > app.log 2>&1 &
```

## 📞 支持

- **测试**: 运行 `cd museum-chat-rag && uv run python test_integrated_system.py`
- **文档**: 查看代码注释和API文档
- **健康检查**: 访问 `/health` 和 `/rag/status` 端点

---

**为博物馆提供智能、个性化、准确的问答服务！**