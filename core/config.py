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
    VERTEX_AI_LOCATION: str = "us-central1"
    VERTEX_AI_CREDENTIALS_PATH: Optional[str] = None

    # Gemini models for transcription and refinement
    OLD_SHIUR_GEMINI_MODEL: str = "gemini-3.1-flash-lite-preview"
    NEW_SHIUR_GEMINI_MODEL: str = "gemini-3-flash-preview"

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
    FORCE_SPLIT_SUMMARY_CHAPTERS: bool = False

    # Service Configuration
    CHECK_INTERVAL_SECONDS: int = 30
    NEW_SHIURIM_PERCENTAGE: float = 0.8

    # Sofer pipeline — set ENABLE_SOFER_PIPELINE=true to activate
    ENABLE_SOFER_PIPELINE: bool = True
    SOFER_FETCH_COUNT: int = 5

    # Refinement method per shiur type: "direct" or "whisper_gemini"
    NEW_SHIUR_REFINEMENT_METHOD: str = "whisper_gemini"
    OLD_SHIUR_REFINEMENT_METHOD: str = "direct"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
