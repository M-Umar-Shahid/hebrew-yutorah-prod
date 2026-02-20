from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperForConditionalGeneration
import torch
from types import SimpleNamespace
import threading
from utils.logger import get_logger
from utils.audio_processing import load_audio, chunk_audio
from utils.text_processing import get_formatted_timestamp
from core.config import settings
import gc

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

class TranscriptionEngine:
    def __init__(self, model_name=settings.WHISPER_MODEL, finetuned_path=settings.WHISPER_FINETUNED_MODEL_PATH,allow_cpu=True):
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if cuda_available else "cpu"

        if torch.cuda.is_available():
            print("GPU name:", torch.cuda.get_device_name(0))
        
        if self.device != "cuda" and not allow_cpu:
            msg = "Transcription requires a GPU (CUDA). No GPU detected. Aborting."
            logger.error(msg)
            raise RuntimeError(msg)
        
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
        waveform, sr = load_audio(audio_path)
        num_samples = waveform.numel() if waveform.dim() >= 1 else len(waveform)
        duration_seconds = float(num_samples) / sr
        chunks = chunk_audio(waveform)
        del waveform
        transcriptions = []
        current_start_sample = 0
    
        total_chunks = len(chunks)
        try:
            for i, chunk in enumerate(chunks):
                pct = int((i + 1) / total_chunks * 100) if total_chunks else 0
                chunk_start_time = current_start_sample / sr
                inputs = self.processor.feature_extractor(chunk, sampling_rate=sr, return_tensors="pt")
                input_features = inputs.input_features.to(self.device)
                del inputs

                if input_features.dim() == 2:
                    input_features = input_features.unsqueeze(0)
                elif input_features.dim() > 3:
                    input_features = input_features.squeeze()
                
                with torch.no_grad():
                    predicted_ids = self.model.generate(input_features, return_timestamps=True)
                del input_features

                seq = (predicted_ids[0] if predicted_ids.dim() == 2 else predicted_ids).cpu()
                offsets = []
                if hasattr(self.processor.tokenizer, "_compute_offsets"):
                    try:
                        offsets = self.processor.tokenizer._compute_offsets(seq, time_precision=0.02)
                    except Exception as e:
                        logger.debug(f"_compute_offsets failed: {e}")
                if not offsets:
                    decoded = self.processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=False, output_offsets=True)
                    output = decoded[0] if isinstance(decoded, list) else decoded
                    offsets = output.get("offsets", []) if isinstance(output, dict) else []

                if offsets:
                    for segment in offsets:
                        transcriptions.append({
                            "text": segment.get("text", ""),
                            "timestamp": get_formatted_timestamp(chunk_start_time, segment.get("timestamp", (0.0, 0.0))),
                        })
                else:
                    chunk_duration_sec = len(chunk) / sr
                    decoded = self.processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
                    text = decoded[0] if isinstance(decoded, list) else (decoded.get("text", "") if isinstance(decoded, dict) else "")
                    if isinstance(text, list):
                        text = (text[0] if text else "") or ""
                    text = (text or "").strip()
                    transcriptions.append({
                        "text": text,
                        "timestamp": get_formatted_timestamp(chunk_start_time, (0.0, chunk_duration_sec)),
                    })
                
                del predicted_ids, seq
                current_start_sample += len(chunk)
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
        finally:
            del chunks
            gc.collect()
            torch.cuda.empty_cache()
        return transcriptions, duration_seconds
