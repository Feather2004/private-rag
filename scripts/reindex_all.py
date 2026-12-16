"""重建全部文档索引（补齐向量 payload 中的权限字段）。"""
from backend.config import ensure_dirs
from backend.database import init_db, list_documents
from backend.rag.pipeline import index_document
from backend.rag.vectorstore import ensure_collection


def main() -> None:
    ensure_dirs()
    init_db()
    ensure_collection()

    docs = list_documents(0, True)
    if not docs:
        print("没有文档需要重建")
        return

    for doc in docs:
        print(f"reindex #{doc['id']} {doc['filename']} ({doc['status']})")
        index_document(doc["id"], doc["filename"], doc["path"])
    print("全部完成")


if __name__ == "__main__":
    main()
