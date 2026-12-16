"""连通性测试：分别验证 LLM 与 Embedding，并校验向量维度。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.rag.embedding import embed_texts  # noqa: E402


def test_llm() -> None:
    print("=" * 50)
    print(f"LLM 地址: {settings.llm_base_url}")
    print(f"LLM 模型: {settings.llm_model}")
    client = OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=60,
    )
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "用一句话介绍你自己。"}],
        temperature=0.2,
    )
    print("LLM 回复:", resp.choices[0].message.content)


def test_embedding() -> None:
    print("=" * 50)
    print(f"Embedding 地址: {settings.embed_base_url}")
    print(f"Embedding 模型: {settings.embed_model}")
    vectors = embed_texts(["这是一段用于测试的文本。"])
    dim = len(vectors[0])
    print(f"Embedding 维度: {dim}")
    print(f"配置 VECTOR_SIZE: {settings.vector_size}")
    if dim == settings.vector_size:
        print("维度匹配 ✅")
    else:
        print("维度不匹配 ❌：请修改 .env 的 VECTOR_SIZE，并清空 data/qdrant 后重启 Qdrant")
        raise SystemExit(1)


if __name__ == "__main__":
    test_llm()
    test_embedding()
    print("=" * 50)
    print("全部连通性测试通过 ✅")
