from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    APP_NAME: str = "Yutorah Transcription Service"
    APP_DESCRIPTION: str = "Audio transcription service using Whisper"

    # Database Configuration
    DATABASE_URL: str

    # Gemini Configuration
    GEMINI_API_KEY: str

    # Vertex AI Configuration
    VERTEX_AI_API_KEY: Optional[str] = None
    VERTEX_AI_PROJECT_ID: Optional[str] = None
    VERTEX_AI_LOCATION: str = "global"
    VERTEX_AI_CREDENTIALS_PATH: Optional[str] = None

    OLD_SHIUR_MODEL: str
    
    NEW_SHIUR_MODEL: str

    ENVIORNMENT: str

    # API Configuration
    X_AUTH_TOKEN: str
    BASE_API_URL: str = "https://transcription.yutorah.org"

    # Whisper Model Configuration
    WHISPER_MODEL: str = 'openai/whisper-large-v3-turbo'
    WHISPER_FINETUNED_MODEL_PATH: str = './whisper-large-turbo-finetuned'
    SAVE_TRANSCRIPTION_JSON: bool = True

    # Audio Processing
    INPUT_DIR: str = "inbox"
    OUTPUT_DIR: str = "transcriptions"
    TARGET_SAMPLE_RATE: int = 16000
    CHUNK_DURATION_SECONDS: int = 30
    SUMMARY_MODEL: str = "gemini-2.5-flash-lite"
    
    # Service Configuration
    CHECK_INTERVAL_SECONDS: int = 30
    NEW_SHIURIM_PERCENTAGE: float = 0.5
    FORCE_SPLIT_SUMMARY_CHAPTERS: bool = False

    # Sofer pipeline — set ENABLE_SOFER_PIPELINE=true to activate.
    # SOFER_API_ENDPOINT is the full URL that returns pending sofer transcriptions.
    ENABLE_SOFER_PIPELINE: bool = False
    SOFER_API_ENDPOINT: Optional[str] = None
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
