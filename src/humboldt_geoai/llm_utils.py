import time
import logging

def call_llm_with_retry(client, max_retries=3, **kwargs):
    """
    Call the LLM with retry logic for timeouts and malformed responses.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            if not hasattr(response, 'choices') or not response.choices:
                raise ValueError("Malformed response: 'choices' missing or empty")
            if not hasattr(response.choices[0], 'message') or not response.choices[0].message:
                raise ValueError("Malformed response: 'message' missing or empty in first choice")
            return response
        except Exception as e:
            if attempt == max_retries - 1:
                logging.exception("LLM call failed after %s attempts: %s", max_retries, e)
                raise ValueError(f"LLM call failed after {max_retries} attempts: {e}") from e
            logging.warning("LLM call failed on attempt %s: %s. Retrying...", attempt + 1, e, exc_info=True)
            time.sleep(1)

    raise ValueError(f"LLM call failed after {max_retries} attempts")
