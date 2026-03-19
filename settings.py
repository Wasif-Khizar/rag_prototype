from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Field names must match the keys in your .env file
    #GOOGLE_API_KEY: str
    # model_name: str = "gemini-2.5-flash-lite"
    model_name: str = "qwen3.5:0.8b"
    embedding_model: str = "qwen3-embedding:0.6b"

    # Tell Pydantic to read from the .env file
    model_config = SettingsConfigDict(
        env_file="dev.env",
        env_file_encoding="utf-8"
    )

# Create a singleton instance to use across your app
settings = Settings()