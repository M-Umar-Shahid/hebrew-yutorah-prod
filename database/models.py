"""
Database models for audio processing jobs using SQLAlchemy ORM
"""
import time
from typing import Optional

from sqlalchemy import Column, BigInteger, String, Text, DateTime, Float, Index, create_engine, func, text, Boolean
from sqlalchemy.exc import OperationalError as SAOperationalError
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from core.config import settings

Base = declarative_base()


def _is_transient_db_disconnect(err: BaseException) -> bool:
    msg = str(err).lower()
    return (
        "server closed the connection unexpectedly" in msg
        or "terminating connection" in msg
        or "connection not open" in msg
        or "could not connect to server" in msg
        or "connection refused" in msg
        or "ssl connection has been closed unexpectedly" in msg
    )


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

    # Metadata from API
    shiurDate = Column(DateTime, nullable=True)
    isNew = Column(Boolean, nullable=True)

    # Refinement Stats
    refinement_input_tokens = Column(BigInteger, nullable=True)
    refinement_output_tokens = Column(BigInteger, nullable=True)
    refinement_thought_tokens = Column(BigInteger, nullable=True)
    refinement_cost = Column(Float, nullable=True)
    refinement_model = Column(String(255), nullable=True)
    refinement_status = Column(String(50), nullable=True, server_default='not_done', default='not_done') # done, not_done, error
    refinement_error = Column(Text, nullable=True)
    refinement_error_chunk = Column(BigInteger, nullable=True)
    refinement_total_chunks = Column(BigInteger, nullable=True)
    refinement_total_tokens = Column(BigInteger, nullable=True) # input + output + thought
    refinement_cost_with_thought = Column(Float, nullable=True) # cost including thought tokens

    # Summary Stats
    summary_input_tokens = Column(BigInteger, nullable=True)
    summary_output_tokens = Column(BigInteger, nullable=True)
    summary_thought_tokens = Column(BigInteger, nullable=True)
    summary_cost = Column(Float, nullable=True)
    summary_total_tokens = Column(BigInteger, nullable=True) # input + output + thought
    summary_cost_with_thought = Column(Float, nullable=True) # cost including thought tokens
    summary_model = Column(String(255), nullable=True)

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
            'audio_duration_seconds': self.audio_duration_seconds,
            'shiurDate': self.shiurDate.isoformat() if self.shiurDate else None,
            'isNew': self.isNew,
            'refinement_input_tokens': self.refinement_input_tokens,
            'refinement_output_tokens': self.refinement_output_tokens,
            'refinement_thought_tokens': self.refinement_thought_tokens,
            'refinement_cost': self.refinement_cost,
            'refinement_model': self.refinement_model,
            'refinement_status': self.refinement_status,
            'refinement_error': self.refinement_error,
            'refinement_error_chunk': self.refinement_error_chunk,
            'refinement_total_chunks': self.refinement_total_chunks,
            'refinement_total_tokens': self.refinement_total_tokens,
            'refinement_cost_with_thought': self.refinement_cost_with_thought,
            'summary_input_tokens': self.summary_input_tokens,
            'summary_output_tokens': self.summary_output_tokens,
            'summary_thought_tokens': self.summary_thought_tokens,
            'summary_total_tokens': self.summary_total_tokens,
            'summary_cost': self.summary_cost,
            'summary_cost_with_thought': self.summary_cost_with_thought,
            'summary_model': self.summary_model
        }


def get_engine():
    """Create database engine from settings"""
    global _ENGINE, _SessionLocal
    if _ENGINE is None:
        # Defensive defaults for long-running workers:
        # - pool_pre_ping: detects dead connections before use
        # - pool_recycle: avoids server-side idle timeouts
        # - keepalives: helps prevent idle connections being killed by network devices
        _ENGINE = create_engine(
            settings.DATABASE_URL,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_size=5,
            max_overflow=10,
            pool_timeout=30,
            connect_args={
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 5,
            },
        )
        _SessionLocal = sessionmaker(bind=_ENGINE)
    return _ENGINE


def dispose_engine():
    """Dispose pooled connections so next checkout reconnects."""
    global _ENGINE, _SessionLocal
    if _ENGINE is not None:
        _ENGINE.dispose()
        _ENGINE = None
        _SessionLocal = None


def get_session():
    """Create database session. Retries once on transient disconnect (e.g. server closed connection)."""
    global _ENGINE, _SessionLocal
    last_err = None
    for attempt in range(2):
        session = None
        try:
            engine = get_engine()
            if _SessionLocal is None:
                _SessionLocal = sessionmaker(bind=engine)
            session = _SessionLocal()
            session.execute(text("SELECT 1"))
            return session
        except Exception as e:
            last_err = e
            if session:
                try:
                    session.close()
                except Exception:
                    pass
            if attempt == 0 and (isinstance(e, SAOperationalError) or _is_transient_db_disconnect(e)):
                dispose_engine()
                time.sleep(0.25)
                continue
            raise
    if last_err is not None:
        raise last_err


_ENGINE: Optional[object] = None
_SessionLocal: Optional[sessionmaker] = None
