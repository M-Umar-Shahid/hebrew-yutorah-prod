import logging
import os
from pathlib import Path
from core.config import settings
# Add TRACE level (25 is between INFO/20 and WARNING/30)
# This allows us to show "important workflow" logs in production without all INFO logs.
TRACE_LEVEL = 25
logging.addLevelName(TRACE_LEVEL, "TRACE")

def trace(self, message, *args, **kwargs):
    if self.isEnabledFor(TRACE_LEVEL):
        self._log(TRACE_LEVEL, message, args, **kwargs)

logging.Logger.trace = trace

def get_logger(name: str = __name__, log_file: str = "lc_compliance.log") -> logging.Logger:
    """
    Initialize and return a logger based on the environment.
    
    ENVIORNMENT:
        - "local": Show everything (DEBUG level)
        - "production": Show important workflow, warnings and errors (TRACE level)
    """
    env = settings.ENVIORNMENT.lower()
    
    # Map environment to logging level
    if env == "production":
        level = TRACE_LEVEL
    else:
        # Default to local/debug mode
        level = logging.DEBUG
    
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        
    return logger