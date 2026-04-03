from datetime import datetime, timezone
from database.models import AudioProcessingJob, get_session
from manager.shiur_api_manager import ShiurAPI
from utils.logger import get_logger
from core.config import settings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Union

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")
FAILED_JOB_STATUSES = ('download_failed', 'transcription_failed', 'crashed')
def get_incomplete_jobs():
    """Fetch audio processing jobs that are not completed and not failed (so they can be processed)"""
    session = None
    try:
        session = get_session()
        jobs = session.query(AudioProcessingJob).filter(
            AudioProcessingJob.status != 'completed',
            ~AudioProcessingJob.status.in_(FAILED_JOB_STATUSES)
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
        file_url = shiur_data.get('url', '') or ''
        
        if not file_url:
            logger.warning(f"Shiur {shiur_id} has no URL, marking as failed in DB and Shiur API")
            session = get_session()
            job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == shiur_id).first()
            if not job:
                shiur_date_val = shiur_data.get('shiurDate')
                if not shiur_date_val: shiur_date_val = None
                
                new_job = AudioProcessingJob(
                    audio_id=shiur_id,
                    file_url='',
                    status='download_failed',
                    error_message='no url found',
                    shiurDate=shiur_date_val,
                    isNew=shiur_data.get('isNew')
                )
                session.add(new_job)
                session.commit()
            update_shiur_api_status(shiur_id, TranscriptionState.PROCESSING_ERROR)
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
        shiur_date_val = shiur_data.get('shiurDate')
        if not shiur_date_val: shiur_date_val = None

        new_job = AudioProcessingJob(
            audio_id=shiur_id,
            file_url=file_url,
            status='pending',
            shiurDate=shiur_date_val,
            isNew=shiur_data.get('isNew')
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

        # Run DB sync for all shiurim in parallel (like Promise.all)
        converted_jobs = []
        with ThreadPoolExecutor(max_workers=min(count, 32)) as executor:
            futures = [executor.submit(_sync_single_shiur_to_db, shiur) for shiur in pending_shiurim]
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        converted_jobs.append(result)
                except Exception as e:
                    logger.error(f"Worker error in fetch_and_sync_shiurim_from_api: {e}")

        return converted_jobs
    except Exception as e:
        logger.error(f"Error fetching from API: {e}")
        return []

def _sync_single_shiur_to_db(shiur: Dict) -> Union[Dict, None]:
    """
    Process one shiur: create/update DB record and optionally mark API failed.
    Uses its own session (thread-safe). Returns job dict for queue or None if skipped/failed.
    """
    session = None
    try:
        audio_id = str(shiur.get('id', ''))
        file_url = shiur.get('url', '') or ''

        if not file_url:
            session = get_session()
            job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == audio_id).first()
            if not job:
                shiur_date_val = shiur.get('shiurDate')
                if not shiur_date_val: shiur_date_val = None

                new_job = AudioProcessingJob(
                    audio_id=audio_id,
                    file_url='',
                    status='download_failed',
                    error_message='no url found',
                    shiurDate=shiur_date_val,
                    isNew=shiur.get('isNew')
                )
                session.add(new_job)
                session.commit()
            if session:
                session.close()
                session = None
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            return None

        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == audio_id).first()

        if job:
            if session:
                session.close()
                session = None
            if job.status in FAILED_JOB_STATUSES:
                return None
            return {'job_id': job.id, 'audio_id': audio_id, 'file_url': file_url}

        shiur_date_val = shiur.get('shiurDate')
        if not shiur_date_val: shiur_date_val = None

        new_job = AudioProcessingJob(
            audio_id=audio_id,
            file_url=file_url,
            status='pending',
            shiurDate=shiur_date_val,
            isNew=shiur.get('isNew')
        )
        session.add(new_job)
        session.commit()
        job_id = new_job.id
        if session:
            session.close()
            session = None
        return {'job_id': job_id, 'audio_id': audio_id, 'file_url': file_url}
    except Exception as e:
        logger.error(f"Error syncing shiur to DB: {e}")
        if session:
            try:
                session.rollback()
            except Exception:
                pass
            try:
                session.close()
            except Exception:
                pass
        return None
    finally:
        if session:
            try:
                session.close()
            except Exception:
                pass

def update_job_status(job_id, status=None, error_message=None, error_type=None, started_at=None, completed_at=None, audio_duration_seconds=None):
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
            if audio_duration_seconds is not None:
                job.audio_duration_seconds = audio_duration_seconds
            job.updated_at = datetime.now(timezone.utc)
            session.commit()
    except Exception as e:
        logger.error(f"Error updating job status: {e}")
        if session:
            session.rollback()
    finally:
        if session:
            session.close()

def update_job_refinement_stats(audio_id, input_tokens=None, output_tokens=None, thought_tokens=None, total_tokens=None, cost=None, cost_with_thought=None, model=None, status=None, error=None, total_chunks=None, error_chunk=None):
    """Update refinement stats in database using audio_id (shiur_id)"""
    session = None
    try:
        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == str(audio_id)).first()
        if job:
            if input_tokens is not None: job.refinement_input_tokens = input_tokens
            if output_tokens is not None: job.refinement_output_tokens = output_tokens
            if thought_tokens is not None: job.refinement_thought_tokens = thought_tokens
            if total_tokens is not None: job.refinement_total_tokens = total_tokens
            if cost is not None: job.refinement_cost = cost
            if cost_with_thought is not None: job.refinement_cost_with_thought = cost_with_thought
            if model is not None: job.refinement_model = model
            if status is not None: job.refinement_status = status
            if error is not None: job.refinement_error = error
            if total_chunks is not None: job.refinement_total_chunks = total_chunks
            if error_chunk is not None: job.refinement_error_chunk = error_chunk
            job.updated_at = datetime.now(timezone.utc)
            session.commit()
    except Exception as e:
        logger.error(f"Error updating job refinement stats for {audio_id}: {e}")
        if session: session.rollback()
    finally:
        if session: session.close()

def update_job_summary_stats(audio_id, input_tokens=None, output_tokens=None, thought_tokens=None, total_tokens=None, cost=None, cost_with_thought=None, model=None):
    """Update summary stats in database using audio_id (shiur_id)"""
    session = None
    try:
        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == str(audio_id)).first()
        if job:
            if input_tokens is not None: job.summary_input_tokens = input_tokens
            if output_tokens is not None: job.summary_output_tokens = output_tokens
            if thought_tokens is not None: job.summary_thought_tokens = thought_tokens
            if total_tokens is not None: job.summary_total_tokens = total_tokens
            if cost is not None: job.summary_cost = cost
            if cost_with_thought is not None: job.summary_cost_with_thought = cost_with_thought
            if model is not None: job.summary_model = model
            job.updated_at = datetime.now(timezone.utc)
            session.commit()
    except Exception as e:
        logger.error(f"Error updating job summary stats for {audio_id}: {e}")
        if session: session.rollback()
    finally:
        if session: session.close()
