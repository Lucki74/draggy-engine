"""Records llama.cpp's answers for the small models in crates/infer-core/tests/common, which the tests compare with.

    mkdir models
    DRAGGY_WRITE_MODELS=$PWD/models cargo test --release -p infer-core --test qwen35 -- --ignored
    python3 scripts/record-llama.py <llama.cpp folder> models crates/infer-core/tests/data/qwen35.json split joined experts joined_experts sparse joined_sparse

For the models in tests/common/decoder.rs it is `--test options` and `options.json gemma3 gemma2 gemma2_bare granite minicpm minicpm_long mistral3 numbers pieces cohere2 cohere2_list`.
For those in tests/common/gated.rs it is `--test gated` and `gated.json minicpm5 minicpm5_q8 minicpm5_plain lfm3 lfm3_q8 lfm3_plain muse muse_q8 muse_plain`.
For those in tests/common/gemma4.rs it is `--test gemma4` and `gemma4.json gemma4 gemma4_plain`.
For those in tests/common/nemochonk.rs it is `--test nemochonk` and `nemochonk.json nemochonk nemochonk_index nemochonk_plain`.

For the models in tests/common/encoder.rs it is `--test embed` and `embed.json nomic nomic_first modern modern_first`. The answers of the HTTP
server for one of them go to `crates/infer-cli/tests/embeddings/llama.json` with `replies:nomic_first`.

Uses llama.cpp's CPU code with unquantized caches. Needs only the Python standard library.
"""

import contextlib
import json
import pathlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

TEXT = "The cat sat on the mat, then it ran away in the rain. Another one ate 12 of them; the hen (in a tin) sang on!"
# An accent that follows its letter, runs of spaces, line ends and digits.
SPLITS = ["cafe\u0301 the e\u0301\u0301n", "a  the\n\n  hen 1234 it's IT'S", "<|im_start|>user\nthe<|im_end|>", "e\u0301!\u0301 \u0301x\r\n\tthe"]
# Runs of line ends and markers, which count in Gemma 4.
SPLITS += ["it\n the\n\n\nhen\n\n\n\n the \n ", "<|turn>user\nthe <|tool_call>on<turn|>\n \u2581</s>"]
# Numbers of many lengths, which NemoChonk cuts into groups of three digits from their end.
SPLITS += ["1 12 123 1234 12345678 x1234567.8901 \u0663\u0664\u0665\u0666 45\u0301678"]
# Special tokens of each kind next to words and spaces.
MORE_SPLITS = {"pieces": ["the <unk> cat<s>the  hen</s> a   the\n<s><s>a", " the", "<s>", "  "]}
# One token, a few, and more than the 64 that llama.cpp takes at once in a gated delta net.
LENGTHS = [1, 2, 5, 40, 80]
# Around the 40 tokens that the index of this model picks.
MORE_LENGTHS = {"nemochonk_index": [39, 41]}
# For models that turn a text into a vector: nothing, a word, accents, other alphabets, special tokens, and 63 tokens and more.
TEXTS = ["", "cat", "The cat sat on the mat.", "Caf\u00e9 CAFE\u0301 na\u00efve", "\u4f60\u597d \u043c\u0438\u0440 \ud55c\uae00", "a[SEP]b [MASK] [UNK] [sep]"]
TEXTS += ["if (x != 0) {\n\treturn a+b;\n}", TEXT, "the " * 61, "the " * 62, "the " * 63, TEXT * 4]

# Requests to /v1/embeddings: texts, token ids and both, formats, the longest text and one more token, and mistakes.
REQUESTS = [{"input": "a cat", "model": "m"}, {"input": ["a cat", "the dog."]}, {"input": ""}, {"input": ["", "a"]}, {"input": [5, 6, 7]}]
REQUESTS += [{"input": [[5, 6], [7]]}, {"input": ["a", [5, 6]]}, {"input": "a cat", "user": "u", "stream": True}]
REQUESTS += [{"input": "a cat", "encoding_format": f} for f in ["float", "base64", "int8"]]
REQUESTS += [{"input": [5] * 2048}, {"input": [5] * 2049}, {"input": ["a", [5] * 2049]}]
REQUESTS += [{}, {"input": None}, {"input": []}, {"input": [[]]}, {"input": 7}, {"input": {"a": 1}}, {"input": ["a", None]}]
REQUESTS += [{"input": [1.5]}, {"input": [-1]}, {"input": [999999]}, [1]]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=60))


def tokens(url, text):
    return post(f"{url}/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]


def scores(url, ids, vocab, letter):
    # The server leaves the scores out when it picks a token that is only a part of a character, so it has to pick a letter.
    # The scores are from before that.
    body = {"prompt": ids, "n_predict": 1, "n_probs": vocab, "logit_bias": [[letter, 1000]], "cache_prompt": False}
    top = post(f"{url}/completion", body)["completion_probabilities"][0]["top_logprobs"]
    by_id = {t["id"]: round(t["logprob"], 5) for t in top}
    return [by_id[i] for i in range(vocab)]


@contextlib.contextmanager
def server(folder, model, *more):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    args = ["-m", model, "--port", str(port), "-ngl", "0", "--device", "none", "--no-warmup", "-t", "2", "-fit", "off", *more]
    process = subprocess.Popen([f"{folder}/llama-server", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                if process.poll() is not None:
                    sys.exit(f"llama-server stopped while loading {model}")
                time.sleep(0.1)
        yield url
    finally:
        process.kill()
        process.wait()


def record(folder, model):
    with server(folder, model, "-c", "1024") as url:
        vocab = json.load(urllib.request.urlopen(f"{url}/v1/models"))["data"][0]["meta"]["n_vocab"]
        ids = tokens(url, TEXT)
        *_, letter = tokens(url, "a")
        name = pathlib.Path(model).stem
        lengths = sorted(LENGTHS + MORE_LENGTHS.get(name, []))
        splits = SPLITS + MORE_SPLITS.get(name, [])
        return {"texts": [[t, tokens(url, t)] for t in splits], "prompt": ids, "scores": [[n, scores(url, ids[:n], vocab, letter)] for n in lengths]}


def vector(url, text):
    [row] = post(f"{url}/v1/embeddings", {"input": text})["data"]
    return [round(v, 7) for v in row["embedding"]]


# Like Draggy starts it.
EMBEDDING = ["--embedding", "-c", "8192", "--parallel", "4", "-b", "2048", "-ub", "2048"]


def record_vectors(folder, model):
    with server(folder, model, *EMBEDDING) as url:
        return [[t, tokens(url, t), vector(url, t)] for t in TEXTS]


def answer(url, body):
    try:
        reply = [200, post(f"{url}/v1/embeddings", body)]
    except urllib.error.HTTPError as e:
        reply = [e.code, json.load(e)]
    for row in reply[1].get("data", []):
        if isinstance(row["embedding"], list):
            row["embedding"] = [round(v, 7) for v in row["embedding"]]
    # Without a name in the request it is the path of the model.
    if "model" in reply[1] and "model" not in body:
        reply[1]["model"] = "PATH"
    return reply


def record_replies(folder, model):
    with server(folder, model, *EMBEDDING) as url:
        return [[body, *answer(url, body)] for body in REQUESTS]


def record_one(folder, models, name):
    if name.startswith("replies:"):
        return record_replies(folder, f"{models}/{name.removeprefix('replies:')}.gguf")
    return (record_vectors if name.startswith(("nomic", "modern")) else record)(folder, f"{models}/{name}.gguf")


llama, models, out, *names = sys.argv[1:]
with open(out, "w", newline="\n") as f:
    json.dump({name: record_one(llama, models, name) for name in names}, f, separators=(",", ":"))
    f.write("\n")
