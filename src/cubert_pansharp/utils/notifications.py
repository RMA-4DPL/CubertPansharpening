import os
import requests

PUSHOVER_ENDPOINT = "https://api.pushover.net/1/messages.json"

def get_pushover_credentials() -> tuple[str, str]:
    """Returns the user key and app token to send pushover notifications."""
    return os.getenv("PUSHOVER_USER_KEY"), os.getenv("PUSHOVER_APP_TOKEN")


def send_pushover_message(content: str) -> None:
    user_key, app_token = get_pushover_credentials()

    payload = {
        "token": app_token,
        "user": user_key,
        "message": content
    }

    response = requests.post(PUSHOVER_ENDPOINT, data=payload)

    response.raise_for_status()
