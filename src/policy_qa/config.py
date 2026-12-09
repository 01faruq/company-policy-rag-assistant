from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str=""
    llm_model: str = "llama-3.3-70b-versatile"
    port: int = 8000
    policies_dir: str = "data/policies"
    
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()