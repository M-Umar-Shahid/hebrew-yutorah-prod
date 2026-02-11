from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperForConditionalGeneration
import torch
from types import SimpleNamespace
import threading
from utils.logger import get_logger
from utils.audio_processing import load_audio, chunk_audio
from utils.text_processing import get_formatted_timestamp
from core.config import settings

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

class TranscriptionEngine:
    def __init__(self, model_name=settings.WHISPER_MODEL, finetuned_path=settings.WHISPER_FINETUNED_MODEL_PATH):
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if cuda_available else "cpu"
        logger.info(f"cuda available: {cuda_available}")
        logger.info(f"Using device: {self.device}")
        logger.info(f"************************************************")
        print("Torch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("CUDA version (torch):", torch.version.cuda)
        print("GPU count:", torch.cuda.device_count())

        if torch.cuda.is_available():
            print("GPU name:", torch.cuda.get_device_name(0))

        logger.info(f"************************************************")
        
        if self.device != "cuda":
            msg = "Transcription requires a GPU (CUDA). No GPU detected. Aborting."
            logger.error(msg)
            raise RuntimeError(msg)
        self.gpu_lock = threading.Lock()
        
        logger.info(f"Loading model on {self.device}...")
        
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name, force_download=True)
        self.tokenizer = WhisperTokenizer.from_pretrained(model_name, task="transcribe")
        self.processor = SimpleNamespace(feature_extractor=self.feature_extractor, tokenizer=self.tokenizer)
        
        checkpoint_path = f"{finetuned_path}/checkpoint-1000"
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
            logger.info(f"Loaded finetuned model from {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Could not load finetuned model from {checkpoint_path}, falling back to base model: {e}")
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
        
        self.model.config.forced_decoder_ids = None
        self.model.generation_config.forced_decoder_ids = None
        self.model.eval()
        self.model.to(self.device)
        logger.info("Model loaded successfully")

    def transcribe_audio_in_chunks(self, audio_path):
        logger.info(f"Starting transcription for {audio_path}")
        waveform, sr = load_audio(audio_path)
        chunks = chunk_audio(waveform)
        logger.info(f"Audio split into {len(chunks)} chunks, starting transcription...")
        transcriptions = []
        current_start_sample = 0
    
        total_chunks = len(chunks)
        for i, chunk in enumerate(chunks):
            pct = int((i + 1) / total_chunks * 100) if total_chunks else 0
            logger.info(f"Progress: chunk {i + 1}/{total_chunks} ({pct}%)")
            chunk_start_time = current_start_sample / sr
            inputs = self.processor.feature_extractor(chunk, sampling_rate=sr, return_tensors="pt")
            input_features = inputs.input_features.to(self.device)
            
            with self.gpu_lock:
                with torch.no_grad():
                    predicted_ids = self.model.generate(input_features, return_timestamps=True)
                output = self.processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=False, output_offsets=True)[0]
            
            for segment in output["offsets"]:
                transcriptions.append({
                    'text': segment['text'],
                    'timestamp': get_formatted_timestamp(chunk_start_time, segment['timestamp']) 
                })
            current_start_sample += len(chunk)
            logger.info(f"Chunk {i + 1}/{total_chunks} done — {len(output['offsets'])} segments, total so far: {len(transcriptions)}")
        logger.info(f"Transcription completed: {len(transcriptions)} segments generated")
        return transcriptions
