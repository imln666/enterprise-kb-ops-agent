from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",#指定本地环境文件
        env_file_encoding="utf-8", #避免中文/特殊字符编码问题
        extra="forbid" #环境文件里出现未声明字段直接报错，防止拼写错误或旧变量静默残留。
    )

    embed_api_key: SecretStr = Field(min_length=1)
    embed_base_url: str = "https://api.openai.com/v1"
    embed_model: str = "text-embedding-3-small"
    embed_batch_size: int = Field(default=64, ge=1, le=256)
    embed_timeout_connect: float = Field(default=10.0, gt=0)
    embed_timeout_read: float = Field(default=60.0, gt=0)

    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1)
    chunk_size: int = Field(default=600, ge=100)
    chunk_overlap: int = Field(default=80, ge=0)

    rerank_enabled: bool = False
    log_level: str = "INFO"
