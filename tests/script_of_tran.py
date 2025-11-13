import os
import threading
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple
from openai import OpenAI

API_KEY = "sk-8e1c89b869304bbe83facbb37b15f591"
BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen-mt-flash"
TOTAL_REQUESTS = 1000
MIN_DELAY_BETWEEN_REQUESTS = 60.0 / TOTAL_REQUESTS

messages = [
    {
        "role": "user",
        "content": "这个视频真的让我蚌埠住笑了。"
    }
]

translation_options = {
    "source_lang": "auto",
    "target_lang": "English"
}


class RateLimiter:
    """A simple thread-safe rate limiter that enforces a minimum interval between acquires.

    Ensures that starts of requests are spaced by at least `min_interval_s`, even across many threads.
    """

    def __init__(self, min_interval_s: float):
        self._min_interval = min_interval_s
        self._lock = threading.Lock()
        self._next_time = 0.0  # monotonic time when next request may start

    def acquire(self) -> None:
        # Reserve a slot spaced by at least min_interval from the previous reservation
        with self._lock:
            now = time.perf_counter()
            if now < self._next_time:
                delay = self._next_time - now
                self._next_time += self._min_interval
            else:
                delay = 0.0
                self._next_time = now + self._min_interval

        if delay > 0:
            time.sleep(delay)


# Global limiter used by all threads
rate_limiter = RateLimiter(MIN_DELAY_BETWEEN_REQUESTS)

def send_once(index: int) -> Optional[Tuple[str, str]]:

    rate_limiter.acquire()

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Capture the wall-clock time at which we send the request
    send_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            extra_body={
                "translation_options": translation_options
            },
        )
        return send_time_str, completion.choices[0].message.content
    except Exception as e:
        print(f"[{index}][{send_time_str}] ERROR: {e}")
        return None


def main():
    successes = 0
    with ThreadPoolExecutor(max_workers=TOTAL_REQUESTS) as executor:
        futures = {executor.submit(send_once, i): i for i in range(TOTAL_REQUESTS)}
        for fut in as_completed(futures):
            idx = futures[fut]
            result = fut.result()
            if result is not None:
                successes += 1
                send_time_str, content = result
                print(f"[{idx}][{send_time_str}] {content}")

    print(f"Completed: {successes}/{TOTAL_REQUESTS}")


if __name__ == "__main__":
    main()
