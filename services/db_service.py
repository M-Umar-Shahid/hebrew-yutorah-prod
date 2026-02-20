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
    """Fetch pending shiurim from API, check/create in DB in parallel, and return with job_id"""
    try:
        api = ShiurAPI()
        new_count = int(count * settings.NEW_SHIURIM_PERCENTAGE)
        old_count = count - new_count

        new_shiurim = []
        old_shiurim = []

        new_shiurim = api.get_pending_shiur(count=new_count,dateFilter=1)
        old_shiurim = api.get_pending_shiur(count=old_count,dateFilter=2)
        pending_shiurim = new_shiurim + old_shiurim

        if not pending_shiurim:
            return []

        converted_jobs = []
        with ThreadPoolExecutor(max_workers=min(count, 32)) as executor:
            futures = [
                executor.submit(_sync_single_shiur_to_db, shiur)
                for shiur in pending_shiurim
            ]

            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        converted_jobs.append(result)
                except Exception as e:
                    logger.error(f"Worker error: {e}")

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
