"""
Database models for audio processing jobs using SQLAlchemy ORM
"""
from sqlalchemy import Column, BigInteger, String, Text, DateTime, Float, Index, create_engine, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from core.config import settings

Base = declarative_base()


class AudioProcessingJob(Base):
    """Model for audio processing jobs table"""
    __tablename__ = 'audio_processing_jobs'
    
    # Primary identification (BIGSERIAL)
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    audio_id = Column(String(255), nullable=False, unique=True)
    
    # File info
    file_url = Column(Text, nullable=False)
    
    # Status (using enum or check constraint)
    status = Column(String(50), nullable=False, server_default='pending')
    # Possible values: pending, downloaded, download_failed, 
    #                  transcribing, transcribed, transcription_failed,
    #                  completed, crashed
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.current_timestamp(), nullable=False)
    updated_at = Column(DateTime, server_default=func.current_timestamp(), onupdate=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    
    # Error info
    error_message = Column(Text, nullable=True)
    error_type = Column(Text, nullable=True)

    # Audio duration in seconds (set when completed)
    audio_duration_seconds = Column(Float, nullable=True)

    # Indexes
    __table_args__ = (
        Index('idx_status', 'status'),
        Index('idx_audio_id', 'audio_id'),
    )
    
    def __repr__(self):
        return f"<AudioProcessingJob(id={self.id}, audio_id='{self.audio_id}', status='{self.status}')>"
    
    def to_dict(self):
        """Convert model instance to dictionary"""
        return {
            'id': self.id,
            'audio_id': self.audio_id,
            'file_url': self.file_url,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'error_message': self.error_message,
            'error_type': self.error_type,
            'audio_duration_seconds': self.audio_duration_seconds
        }


def get_engine():
    """Create database engine from settings"""
    return create_engine(settings.DATABASE_URL)


def get_session():
    """Create database session"""
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()
