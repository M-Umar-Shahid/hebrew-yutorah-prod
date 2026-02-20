from datetime import datetime, timezone
from database.models import AudioProcessingJob, get_session
from manager.shiur_api_manager import ShiurAPI
from utils.logger import get_logger
from core.config import settings

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

def get_incomplete_jobs():
    """Fetch all audio processing jobs from database that are not completed"""
    session = None
    try:
        session = get_session()
        jobs = session.query(AudioProcessingJob).filter(
            AudioProcessingJob.status != 'completed'
        ).all()
        return jobs
    except Exception as e:
        logger.error(f"Error fetching incomplete jobs from database: {e}")
        return []
    finally:
        if session:
            session.close()

def get_or_create_job_from_shiur(shiur_data):
    """Get existing job from DB or create new one from shiur API data"""
    session = None
    try:
        shiur_id = str(shiur_data.get('id', ''))
        file_url = shiur_data.get('url', '')
        
        if not file_url:
            logger.warning(f"Shiur {shiur_id} has no URL, skipping...")
            return None
        
        session = get_session()
        
        # Check if job already exists
        job = session.query(AudioProcessingJob).filter(
            AudioProcessingJob.audio_id == shiur_id
        ).first()
        
        if job:
            logger.info(f"Job already exists for audio_id: {shiur_id} (status: {job.status})")
            return job
        
        # Create new job
        new_job = AudioProcessingJob(
            audio_id=shiur_id,
            file_url=file_url,
            status='pending'
        )
        session.add(new_job)
        session.commit()
        logger.info(f"Created new job for audio_id: {shiur_id}")
        return new_job
        
    except Exception as e:
        logger.error(f"Error getting/creating job from shiur data: {e}")
        if session:
            session.rollback()
        return None
    finally:
        if session:
            session.close()

def fetch_and_sync_shiurim_from_api(count=10):
    """Fetch pending shiurim from API, check/create in DB, and return with job_id"""
    try:
        api = ShiurAPI()
        
        # Split count: 30% new, 70% old
        new_count = int(count * settings.OLD_NEW_SHIURIM_RATIO)
        old_count = count - new_count
        
        pending_shiurim = []
        if new_count > 0:
            try:
                pending_shiurim.extend(api.get_pending_shiur(count=new_count, is_new=True))
            except Exception as e:
                logger.error(f"Error fetching new shiurim: {e}")
                
        if old_count > 0:
            try:
                pending_shiurim.extend(api.get_pending_shiur(count=old_count, is_new=False))
            except Exception as e:
                logger.error(f"Error fetching old shiurim: {e}")

        if not pending_shiurim:
            return []
    
        converted_jobs = []
        session = None
        try:
            session = get_session()
            for shiur in pending_shiurim:
                audio_id = str(shiur.get('id', ''))
                file_url = shiur.get('url', '')
                
                if not file_url:
                    continue
                
                # Check if job exists in DB
                job = session.query(AudioProcessingJob).filter(
                    AudioProcessingJob.audio_id == audio_id
                ).first()
                
                if job:
                    # Job exists, use its job_id
                    converted_jobs.append({
                        'job_id': job.id,
                        'audio_id': audio_id,
                        'file_url': file_url
                    })
                else:
                    # Create new job in DB
                    new_job = AudioProcessingJob(
                        audio_id=audio_id,
                        file_url=file_url,
                        status='pending'
                    )
                    session.add(new_job)
                    session.commit()
                    converted_jobs.append({
                        'job_id': new_job.id,
                        'audio_id': audio_id,
                        'file_url': file_url
                    })
        finally:
            if session:
                session.close()
        
        return converted_jobs
    except Exception as e:
        logger.error(f"Error fetching from API: {e}")
        return []

def update_job_status(job_id, status=None, error_message=None, error_type=None, started_at=None, completed_at=None):
    """Update job status in database"""
    session = None
    try:
        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.id == job_id).first()
        if job:
            if status is not None:
                job.status = status
            if error_message is not None:
                job.error_message = error_message
            if error_type is not None:
                job.error_type = error_type
            if started_at is not None:
                job.started_at = started_at
            if completed_at is not None:
                job.completed_at = completed_at
            job.updated_at = datetime.now(timezone.utc)
            session.commit()
    except Exception as e:
        logger.error(f"Error updating job status: {e}")
        if session:
            session.rollback()
    finally:
        if session:
            session.close()
