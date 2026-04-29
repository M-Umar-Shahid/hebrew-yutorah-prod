import bisect
import re
from typing import Dict, List, Any
from rapidfuzz import fuzz
from utils.logger import get_logger

logger = get_logger(__name__, "word_level_refinement_service.log")


def _normalize(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'[֑-ׇ]', '', text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _build_text_index(words: List[Dict[str, Any]]):
    normalized_words = []
    positions = []
    current_offset = 0
    for i, w in enumerate(words):
        word_text = w.get("word") or w.get("text") or ""
        if word_text:
            clean_word = _normalize(word_text)
            if clean_word:
                normalized_words.append(clean_word)
                positions.append((current_offset, i))
                current_offset += len(clean_word) + 1
    return " ".join(normalized_words), positions


def _find_in_index(sentence: str, full_text_norm: str) -> int:
    clean_sent = _normalize(sentence)
    if not clean_sent:
        return -1
    found_pos = full_text_norm.find(clean_sent)
    if found_pos == -1:
        alignment = fuzz.partial_ratio_alignment(clean_sent, full_text_norm)
        if alignment and alignment.score >= 80:
            found_pos = alignment.dest_start
        if found_pos == -1:
            first_words = clean_sent.split()[:5]
            if len(first_words) >= 2:
                prefix = " ".join(first_words)
                alignment = fuzz.partial_ratio_alignment(prefix, full_text_norm)
                if alignment and alignment.score >= 90:
                    found_pos = alignment.dest_start
        if found_pos == -1 and len(clean_sent.split()) >= 8:
            alignment = fuzz.partial_ratio_alignment(clean_sent, full_text_norm)
            if alignment and alignment.score >= 60:
                found_pos = alignment.dest_start
                logger.debug(f"Best-effort match (score={alignment.score:.0f}) for: '{sentence[:60]}'")
    return found_pos


def _get_duration(words: List[Dict[str, Any]]) -> float:
    if not words:
        return 0.0
    try:
        return float(words[-1].get("end", words[-1].get("start", 0)))
    except (ValueError, TypeError):
        return 0.0


def resolve_chapters_timestamps(summary_data: Dict[str, Any], words: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not summary_data or "chapters" not in summary_data or not words:
        return summary_data

    full_text_norm, positions = _build_text_index(words)
    if not positions:
        return summary_data

    chapters = summary_data["chapters"]

    for chapter in chapters:
        sent = chapter.get("starting_sentence", "").strip()
        chapter["_word_idx"] = None
        if not sent:
            continue
        found_pos = _find_in_index(sent, full_text_norm)
        if found_pos != -1:
            idx_pos = bisect.bisect_right(positions, (found_pos, float('inf'))) - 1
            chapter["_word_idx"] = positions[idx_pos][1] if idx_pos >= 0 else 0

    last_found_idx = -1
    for chap in chapters:
        w_idx = chap.get("_word_idx")
        if w_idx is not None:
            if w_idx <= last_found_idx:
                logger.debug(f"Discarding non-advancing match (word_idx={w_idx}) for chapter '{chap.get('title')}'")
                chap["_word_idx"] = None
            else:
                last_found_idx = w_idx

    resolved_indices = []
    for i, chap in enumerate(chapters):
        if chap.get("_word_idx") is not None:
            resolved_indices.append((i, chap["_word_idx"]))

    if not resolved_indices:
        resolved_indices = [(0, 0)]

    if resolved_indices[0][0] != 0:
        resolved_indices.insert(0, (0, 0))
    if resolved_indices[-1][0] != len(chapters) - 1:
        resolved_indices.append((len(chapters) - 1, len(words) - 1))

    for chap_idx, word_idx in resolved_indices:
        chapters[chap_idx]["_word_idx"] = word_idx

    for k in range(len(resolved_indices) - 1):
        c_start, w_start = resolved_indices[k]
        c_end, w_end = resolved_indices[k + 1]
        num_chaps = c_end - c_start
        num_words = w_end - w_start
        for offset in range(1, num_chaps):
            chapters[c_start + offset]["_word_idx"] = w_start + int(offset * num_words / num_chaps)

    for chap in chapters:
        if chap.get("_word_idx") is None:
            chap["_word_idx"] = 0

    total_duration = _get_duration(words)

    for i, chapter in enumerate(chapters):
        curr_w = chapter["_word_idx"]

        if i == 0:
            chapter["start_seconds"] = 0.0
        else:
            chapter["start_seconds"] = float(words[curr_w].get("start", 0))

        if i < len(chapters) - 1:
            next_w = chapters[i + 1]["_word_idx"]
            if next_w > curr_w:
                target_end_word_idx = next_w - 1
                chapter["end_seconds"] = float(
                    words[target_end_word_idx].get("end", words[target_end_word_idx].get("start", 0))
                )
            else:
                # next chapter maps to the same word; look ahead for the first chapter
                # that advances past curr_w so we can compute a real end time.
                lookahead_end = None
                for j in range(i + 2, len(chapters)):
                    future_w = chapters[j]["_word_idx"]
                    if future_w > curr_w:
                        lookahead_end = float(
                            words[future_w - 1].get("end", words[future_w - 1].get("start", 0))
                        )
                        break
                chapter["end_seconds"] = lookahead_end if lookahead_end is not None else chapter["start_seconds"]
        else:
            chapter["end_seconds"] = total_duration

        if chapter["end_seconds"] < chapter["start_seconds"]:
            chapter["end_seconds"] = chapter["start_seconds"]

        for field in ["starting_sentence", "start", "end", "_word_idx"]:
            if field in chapter:
                del chapter[field]

    # Drop chapters that are too short — these are bad timestamp matches.
    # Extend the previous chapter's end_seconds to absorb the dropped one.
    MIN_CHAPTER_DURATION_SEC = 10.0
    if len(chapters) > 1:
        valid: list = []
        for chap in chapters:
            chap_duration = chap["end_seconds"] - chap["start_seconds"]
            if chap_duration >= MIN_CHAPTER_DURATION_SEC:
                valid.append(chap)
            else:
                logger.warning(
                    f"Dropped degenerate chapter '{chap.get('title', '')}' "
                    f"({chap_duration:.2f}s) — bad timestamp match"
                )
                if valid:
                    valid[-1]["end_seconds"] = chap["end_seconds"]
        summary_data["chapters"] = valid if valid else [chapters[0]]

    return summary_data


def resolve_quiz_timestamps(summary_data: Dict[str, Any], words: List[Dict[str, Any]]) -> Dict[str, Any]:
    quiz = (summary_data or {}).get("quiz")
    if not quiz or not words:
        return summary_data

    full_text_norm, positions = _build_text_index(words)
    if not positions:
        return summary_data

    def _resolve_question(question: Dict[str, Any]) -> None:
        sent = question.pop("answer_sentence", None)
        if not sent:
            return
        found_pos = _find_in_index(sent.strip(), full_text_norm)
        if found_pos != -1:
            idx_pos = bisect.bisect_right(positions, (found_pos, float('inf'))) - 1
            word_idx = positions[idx_pos][1] if idx_pos >= 0 else 0
            question["start_seconds"] = float(words[word_idx].get("start", 0))

    for q in quiz.get("ReviewQuestions", []):
        _resolve_question(q)
    for q in quiz.get("DiscussionQuestions", []):
        _resolve_question(q)

    return summary_data
