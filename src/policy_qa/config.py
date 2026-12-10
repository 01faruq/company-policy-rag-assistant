from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str=""
    llm_model: str = "openai/gpt-oss-120b"
    port: int = 8000
    policies_dir: str = "data/policies"
    top_k: int = 7
    
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()