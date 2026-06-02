import json
import requests
from typing import Dict, List, Optional, Union
from enum import Enum
from core.config import settings


class TranscriptionState(Enum):
    """Enum for transcription states"""
    UNPROCESSED = 0
    FILE_DOWNLOADED = 1
    FILE_NOT_FOUND = 2
    PROCESSING_STARTED = 3
    PROCESSING_COMPLETED = 4
    PROCESSING_ERROR = 5


class ShiurAPI:
    """Class for handling shiur transcription API operations"""
    
    def __init__(self, base_url: str = "https://transcription.yutorah.org"):
        """
        Initialize the ShiurAPI class
        
        Args:
            base_url (str): Base URL for the API
        """
        self.base_url = base_url.rstrip('/')
        self.auth_token = settings.X_AUTH_TOKEN
        
        if not self.auth_token:
            raise ValueError("X_AUTH_TOKEN environment variable is required")
        
        self.headers = {
            'X-Auth-Token': self.auth_token,
            'Content-Type': 'application/json'
        }
    
    def get_pending_shiur(self, count: int = 1, dateFilter: int = 0) -> List[Dict]:
        """
        Get pending shiur transcriptions
        
        Args:
            count (int): Number of pending transcriptions to retrieve
            dateFilter (int): Filter by new (2) or old (1) shiurim (dateFilter API param)
            
        Returns:
            List[Dict]: List of pending shiur objects
            
        Raises:
            requests.RequestException: If the API request fails
        """

        if dateFilter not in (0, 1, 2):
            raise ValueError(
                f"Invalid dateFilter value: {dateFilter}. Allowed values are 0, 1, 2."
            )
        
        url = f"{self.base_url}/shiur/pending-transcriptions"
        params = {'count': count,'dateFilter': dateFilter}
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            response = response.json()
            return response
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to get pending shiur: {str(e)}")

    def get_pending_refinement(self, count: int = 1, dateFilter: int = 0) -> List[Dict]:
        """
        Get pending shiur refinements
        
        Args:
            count (int): Number of pending refinements to retrieve
            dateFilter (int): Filter by new (2) or old (1) shiurim (dateFilter API param)
            
        Returns:
            List[Dict]: List of pending refinement objects
            
        """
        if dateFilter not in (0, 1, 2):
            raise ValueError(
                f"Invalid dateFilter value: {dateFilter}. Allowed values are 0, 1, 2."
            )
            
        url = f"{self.base_url}/shiur/transcriptions"
        params = {'count': count, 'dateFilter': dateFilter}
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            response = response.json()
            return response
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to get pending refinement: {str(e)}")

    def get_shiur_transcription(self, shiur_id: Union[str, int]) -> Dict:
        """
        Fetch a single shiur's transcription payload (word-level Whisper output and metadata).

        Endpoint: GET {base_url}/shiur/transcriptions/{shiur_id}

        Returns a dict with keys such as: shiurId, transcriptionSource, transcription
        (list of {word, start, end, probability}), summary, chapters, quiz, levelTag, etc.
        """
        url = f"{self.base_url}/shiur/transcriptions/{shiur_id}"
        try:
            response = requests.get(url, headers=self.headers, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, "response") and e.response is not None:
                error_msg = (
                    f"HTTP {e.response.status_code} — {e.response.text[:500]} — {error_msg}"
                )
            raise requests.RequestException(
                f"Failed to get shiur transcription for {shiur_id}: {error_msg}"
            )

    def update_shiur(self, shiur_id: Union[str, int], new_state: TranscriptionState) -> Dict:
        """
        Update the status of a shiur transcription
        
        Args:
            shiur_id (Union[str, int]): The ID of the shiur to update
            new_state (TranscriptionState): The new state to set
            
        Returns:
            Dict: Response from the API
            
        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-progress/{shiur_id}"
        params = {'newState': f"{new_state.value}"}
        
        try:
            response = requests.patch(url, headers=self.headers, params=params)
            response.raise_for_status()
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"Status: {e.response.status_code}, Response: {e.response.text[:500]}, Error: {str(e)}"
            raise requests.RequestException(f"Failed to update shiur status: {error_msg}")
    
    def complete_shiur(self, shiur_id, data) -> Dict:
        """
        Mark a shiur transcription as complete
        
        Args:
            shiur_id (Union[str, int]): The ID of the shiur to mark as complete
            data (Union[str, Dict, List]): JSON string or dict/list containing transcription data
            
        Returns:
            Dict: Response from the API
            
        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-complete/{shiur_id}"
        
        try:
            # API expects body as a JSON-encoded string (like Postman raw JSON)
            # Even if data is already a string, we need to JSON-encode it (wrap in quotes)
            if isinstance(data, str):
                # JSON-encode the string (wraps it in quotes like Postman does)
                json_data = json.dumps(data, ensure_ascii=False)
                response = requests.post(url, headers=self.headers, data=json_data)
            else:
                # Convert dict/list to JSON string
                json_data = json.dumps(data, ensure_ascii=False)
                response = requests.post(url, headers=self.headers, data=json_data)
            
            response.raise_for_status()
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to complete shiur: {str(e)}")

    def complete_json_shiur(self, shiur_id: Union[str, int], segments: List[Dict]) -> Dict:
        """
        Mark a shiur transcription as complete by sending JSON array of segments.

        Endpoint: POST {base_url}/shiur/transcription-complete-json/{shiur_id}
        Body: [{"text": "...", "timestamp": "start , end"}, ...]

        Args:
            shiur_id (Union[str, int]): The ID of the shiur to mark as complete
            segments (List[Dict]): List of dicts with "text" and "timestamp" keys

        Returns:
            Dict: Response from the API

        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-complete-json/{shiur_id}"
        try:
            json_data = json.dumps(segments, ensure_ascii=False)
            response = requests.post(url, headers=self.headers, data=json_data)
            response.raise_for_status()
            return response.json() if response.text else {}
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to complete shiur (JSON): {str(e)}")

    def get_shiur_details(self, shiur_id: Union[str, int]) -> Dict:
        """
        Fetch shiur metadata from the public YUTorah API.

        Returns a dict with keys: shiur_title, shiur_teachers, shiur_length,
        shiur_date, shiur_description.
        Returns an empty dict on any failure so the caller can proceed without metadata.
        """
        public_base = "https://public-api.yutorah.org"
        try:
            user_uuid = ""
            token_resp = requests.get(f"{public_base}/login/guestToken", timeout=10)
            if token_resp.status_code == 200 and token_resp.text.strip():
                user_uuid = token_resp.json().get("UserUUID", "")
            auth_headers = {"Authorization": f"Bearer {user_uuid}"}

            details_resp = requests.get(
                f"{public_base}/shiur/details",
                params={"shiurID": shiur_id},
                headers=auth_headers,
                timeout=15,
            )
            details_resp.raise_for_status()
            data = details_resp.json()

            teachers = ", ".join(
                t.get("teacherName", "") for t in data.get("shiurTeachers", [])
            )
            raw_length = (data.get("shiurLength") or "").split(".")[0]

            raw_url = data.get("shiurURL") or data.get("downloadURL", "")
            if raw_url and not raw_url.startswith("http"):
                raw_url = f"https://shiurim.yutorah.net{raw_url}"

            return {
                "shiur_title": data.get("shiurTitle", ""),
                "shiur_teachers": teachers,
                "shiur_length": raw_length,
                "shiur_date": (data.get("shiurDate") or "").split("T")[0],
                "shiur_description": data.get("shiurDescription", ""),
                "shiur_url": raw_url,
            }
        except Exception:
            return {}

    def submit_refined_transcription(
        self,
        shiur_id: Union[str, int],
        transcription: List[Dict],
        refined_by: str,
        chapters: List[Dict] = None,
        summary: str = "",
        quiz: Optional[List] = None,
        level_tag: Optional[str] = None,
    ) -> Dict:
        """
        Submit a fully refined transcription with metadata.

        Endpoint: POST {base_url}/shiur/refined-transcription/{shiur_id}
        Body:
        {
            "transcription": [{"text": "...", "timestamp": "..."}, ...],
            "chapters": [...],
            "summary": "...",
            "quiz": [...],
            "refinedBy": "...",
            "levelTag": "..."
        }

        Args:
            shiur_id: The ID of the shiur
            transcription: List of refined segments with "text" and "timestamp"
            refined_by: Model name that was used for transcription/refinement
            chapters: Chapter breakdown list of objects (title, summary, start_seconds, end_seconds)
            summary: Summary string
            quiz: List of quiz items (default empty list)

        Returns:
            Dict: Response from the API

        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-refined-complete/{shiur_id}"
        payload = {
            "transcription": transcription,
            "chapters": chapters if chapters is not None else [],
            "summary": summary,
            "quiz": quiz if quiz is not None else [
                {
                    "question": "",
                    "answer": ""
                }
            ],
            "refinedBy": refined_by,
            "levelTag": level_tag
        }
        try:
            response = requests.post(
                url,
                headers=self.headers,
                data=json.dumps(payload, ensure_ascii=False)
            )
            response.raise_for_status()
            return response.json() if response.text else {}
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"HTTP {e.response.status_code} - {e.response.text[:500]} - {str(e)}"
            raise requests.RequestException(f"Failed to submit refined transcription: {error_msg}")

    def get_pending_sofer_transcriptions(self, count: int = 50) -> List[Dict]:
        """
        Fetch pending sofer transcriptions.

        Endpoint: GET {base_url}/shiur/sofer-transcriptions?count={count}
        Returns list of dicts with keys: shiurId, refinedTranscription, TranscriptionSource
        """
        url = f"{self.base_url}/shiur/sofer-transcriptions"
        try:
            response = requests.get(url, headers=self.headers, params={"count": count}, timeout=30)
            response.raise_for_status()
            result = response.json()
            return result if isinstance(result, list) else result.get("data", [])
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"HTTP {e.response.status_code} - {e.response.text[:300]} - {str(e)}"
            raise requests.RequestException(f"Failed to fetch sofer transcriptions: {error_msg}")

    def submit_sofer_result(
        self,
        shiur_id: Union[str, int],
        chapters: List[Dict] = None,
        summary: str = "",
        quiz: Optional[Dict] = None,
        level_tag: Optional[str] = None,
    ) -> Dict:
        """
        Submit sofer summary/chapters/quiz.

        Endpoint: POST {base_url}/shiur/sofer-transcriptions-complete/{shiur_id}
        Body: { "chapters": [...], "summary": "...", "quiz": {...}, "levelTag": "..." }
        """
        url = f"{self.base_url}/shiur/sofer-transcriptions-complete/{shiur_id}"
        payload: Dict = {
            "chapters": chapters if chapters is not None else [],
            "summary": summary,
            "quiz": quiz if quiz is not None else {},
            "levelTag": level_tag
        }
        try:
            response = requests.post(url, headers=self.headers, data=json.dumps(payload, ensure_ascii=False))
            response.raise_for_status()
            return response.json() if response.text else {}
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"HTTP {e.response.status_code} - {e.response.text[:500]} - {str(e)}"
            raise requests.RequestException(f"Failed to submit sofer result: {error_msg}")

