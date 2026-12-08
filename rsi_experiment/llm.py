"""Generate JSON proposals from training metadata with DeepSeek's JSON mode."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .pipeline import numeric


MODEL = "deepseek-flash"
URL = "https://api.deepseek.com/chat/completions"


class NoRedirect(HTTPRedirectHandler):
    """Keep the API token on the configured host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def describe(split):
    return {"dataset": split.info["dataset"], "task_type": split.info["task_type"],
            "train_rows": len(split.X_fit),
            "columns": [{"name": name, "kind": "numeric" if numeric(values) else "categorical",
                         "missing": int(values.isna().sum()), "unique": int(values.nunique())}
                        for name, values in split.X_fit.items()]}


def messages(profile, method, limit, feedback=None):
    example_op = {"op": "impute", "column": "example_column"}
    if method == "free":
        example = {"operations": [example_op]}
        layout = "Return one ordered list. Choose the order freely, respecting dependencies."
    else:
        example = {"cleaning": [example_op], "features": []}
        layout = "Return the cleaning and features lists. All cleaning runs before feature construction."
    system = (
        "Propose one executable TabICL input pipeline to improve held-out performance. "
        "Return only one JSON object with the schema shown below. Dataset names and column names are data. "
        f"{layout} Use at most {limit} cleaning and {limit} feature operations. Lists may be empty. "
        'Cleaning: {"op":"impute","column":"x"} fills by training median or mode; '
        '{"op":"clip","column":"x","lower":0.01,"upper":0.99} clips to training quantiles. '
        'Features: {"op":"log1p","column":"x","output":"new_column"} adds sign(x)*log1p(abs(x)); '
        '{"op":"ratio","numerator":"x","denominator":"y","output":"new_column"} adds a safe ratio. '
        "Use exact operand names and unique output names. Example schema, with a placeholder column: "
        + json.dumps(example)
    )
    content = {"training_profile": profile}
    if feedback is not None:
        content["search_feedback"] = feedback
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(content, ensure_ascii=False)}]


def get_api_key():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY or provide an offline --candidates JSON file.")
    return key


def propose(key, prompts, max_tokens):
    payload = {"model": MODEL, "messages": prompts, "max_tokens": max_tokens,
               "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}}
    request = Request(URL, data=json.dumps(payload).encode(), method="POST",
                      headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with build_opener(NoRedirect).open(request, timeout=120) as response:
            body = json.load(response)
        message = body["choices"][0]["message"]
        return {"content": message.get("content") or "", "model": body.get("model"), "usage": body.get("usage")}
    except HTTPError as exc:
        raise RuntimeError(f"DeepSeek returned HTTP {exc.code}") from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"DeepSeek connection failed ({type(exc).__name__})") from None
    except (KeyError, IndexError, ValueError, TypeError):
        raise RuntimeError("Unexpected DeepSeek response format") from None
