
import os
import requests
from dotenv import load_dotenv

load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_TOKEN")
API_URL = "https://api.apify.com/v2/users/me"


def verify_apify_connection():
    if not APIFY_TOKEN:
        raise RuntimeError("APIFY_TOKEN is missing from .env")

    try:
        response = requests.get(
            API_URL,
            headers={"Authorization": f"Bearer {APIFY_TOKEN}"},
            timeout=30,
        )

        if response.status_code == 200:
            account = response.json().get("data", {})
            print("Apify connection successful!")
            print("Account username:", account.get("username", "Available"))
            print("Account ID:", account.get("id", "Available"))
            return True

        print("Apify authentication failed.")
        print("HTTP status:", response.status_code)
        print("Response:", response.text[:500])
        return False

    except requests.RequestException as exc:
        print("Apify connection error:", exc)
        return False


if __name__ == "__main__":
    verify_apify_connection()

