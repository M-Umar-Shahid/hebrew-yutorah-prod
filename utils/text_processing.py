def combine_text_segments(transcription_data):
    """Extract all text segments and combine into a single string"""
    text_segments = [segment.get('text', '') for segment in transcription_data]
    full_text = ' '.join(text_segments)
    return full_text

def get_formatted_timestamp(chunk_start_time, timestamp):
    def format_time_hhmmssms(seconds: float):
        total_ms = int(round(seconds * 1000))
        hours, remainder = divmod(total_ms, 3600000)
        minutes, remainder = divmod(remainder, 60000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours}:{minutes:02}:{secs}:{millis}"

    start_offset, end_offset = timestamp
    start = format_time_hhmmssms(chunk_start_time + start_offset)
    end = format_time_hhmmssms(chunk_start_time + end_offset)
    return f'{start} , {end}'
