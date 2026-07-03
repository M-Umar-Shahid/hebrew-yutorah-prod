from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    APP_NAME: str = "Yutorah Transcription Service"
    APP_DESCRIPTION: str = "Audio transcription service using Whisper"

    # Database Configuration
    DATABASE_URL: str

    # Gemini Configuration
    GEMINI_API_KEY: str

    OLD_SHIUR_MODEL: str
    
    NEW_SHIUR_MODEL: str

    ENVIORNMENT: str

    # API Configuration
    X_AUTH_TOKEN: str
    BASE_API_URL: str = "https://transcription.yutorah.org"
    TRANSCODER_BASE_URL: str = "https://uploader.yutorah.org"

    # Whisper Model Configuration
    WHISPER_MODEL: str = 'openai/whisper-large-v3-turbo'
    WHISPER_FINETUNED_MODEL_PATH: str = './whisper-large-turbo-finetuned'
    SAVE_TRANSCRIPTION_JSON: bool = True

    # Audio Processing
    INPUT_DIR: str = "inbox"
    OUTPUT_DIR: str = "transcriptions"
    TARGET_SAMPLE_RATE: int = 16000
    CHUNK_DURATION_SECONDS: int = 30
    
    # Service Configuration
    CHECK_INTERVAL_SECONDS: int = 30
    NEW_SHIURIM_PERCENTAGE: float = 0.8
    SUMMARY_MODEL: str = "gemini-2.5-flash-lite"

    class Config:
        env_file = ".env"

settings = Settings()
