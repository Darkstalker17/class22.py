import base64
import requests
from config100 import HF_API_KEY

API_URL = "https://router.huggingface.co/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json",
}

# Vision-capable models
MODELS = [
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "zai-org/GLM-4.5V",
]


def data_url(image_bytes: bytes) -> str:
    """
    Convert image bytes into base64 data URL.
    """
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def extract_error(response: requests.Response) -> str:
    """
    Extract readable API error.
    """
    try:
        data = response.json()
        return data.get("error", {}).get("message", str(data))
    except Exception:
        return response.text or "Unknown error"


def box(title: str, lines: list[str], icon: str = "ℹ️"):
    """
    Pretty terminal box.
    """
    width = max(len(title) + 4, *(len(line) for line in lines), 30)

    print("\n┌" + "─" * (width + 2) + "┐")
    print(f"│ {icon} {title.ljust(width)} │")
    print("├" + "─" * (width + 2) + "┤")

    for line in lines:
        print(f"│ {line.ljust(width)} │")

    print("└" + "─" * (width + 2) + "┘")


def caption_single_image():
    """
    Load image and generate caption.
    """

    image_source = input(
        "Enter image file path (default: test.jpg): "
    ).strip() or "test.jpg"

    # Load image
    try:
        with open(image_source, "rb") as f:
            image_bytes = f.read()

    except Exception as e:
        box(
            "File Error",
            [
                f"Could not load: {image_source}",
                f"Reason: {e}",
            ],
            "❌",
        )
        return

    image_data = data_url(image_bytes)

    base_payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Give a short caption for this image."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data
                        }
                    },
                ],
            }
        ],
        "max_tokens": 60,
        "temperature": 0.2,
    }

    last_error = None

    for model in MODELS:

        print(f"\nTrying model: {model}")

        payload = {
            **base_payload,
            "model": model,
        }

        try:
            response = requests.post(
                API_URL,
                headers=HEADERS,
                json=payload,
                timeout=120,
            )

        except requests.RequestException as e:
            last_error = f"Request failed: {e}"
            continue

        # Debug output
        print("Status Code:", response.status_code)

        if response.status_code != 200:
            last_error = extract_error(response)
            print("API Error:", last_error)
            continue

        try:
            data = response.json()

        except Exception:
            last_error = "Invalid JSON response"
            print(response.text)
            continue

        caption = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )

        if caption:
            box(
                "Image Caption Generated",
                [
                    f"Image: {image_source}",
                    "",
                    "Caption:",
                    caption,
                ],
                "🎉",
            )
            return

        last_error = "No caption returned."

    box(
        "Caption Failed",
        [
            f"Image: {image_source}",
            f"Error: {last_error or 'Unknown error'}",
        ],
        "❌",
    )


def main():
    print("\n=== Hugging Face Vision Captioning ===")
    caption_single_image()


if __name__ == "__main__":
    main()