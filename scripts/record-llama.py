"""Records llama.cpp's answers for the small models in crates/infer-core/tests/common, which the tests compare with.

    mkdir models
    DRAGGY_WRITE_MODELS=$PWD/models cargo test --release -p infer-core --test qwen35 -- --ignored
    python3 scripts/record-llama.py <llama.cpp folder> models crates/infer-core/tests/data/qwen35.json split joined experts joined_experts sparse joined_sparse

For the models in tests/common/decoder.rs it is `--test options` and `options.json gemma3 gemma2 granite numbers`.
For those in tests/common/gated.rs it is `--test gated` and `gated.json minicpm5 minicpm5_q8 minicpm5_plain`.
For those in tests/common/gemma4.rs it is `--test gemma4` and `gemma4.json gemma4 gemma4_plain`.

Uses llama.cpp's CPU code with unquantized caches. Needs only the Python standard library.
"""

import json
import subprocess
import sys
import time
import urllib.request

PORT = 18997
TEXT = "The cat sat on the mat, then it ran away in the rain. Another one ate 12 of them; the hen (in a tin) sang on!"
# An accent that follows its letter, runs of spaces, line ends and digits.
SPLITS = ["cafe\u0301 the e\u0301\u0301n", "a  the\n\n  hen 1234 it's IT'S", "<|im_start|>user\nthe<|im_end|>", "e\u0301!\u0301 \u0301x\r\n\tthe"]
# Runs of line ends and markers, which count in Gemma 4.
SPLITS += ["it\n the\n\n\nhen\n\n\n\n the \n ", "<|turn>user\nthe <|tool_call>on<turn|>\n \u2581</s>"]
# Numbers of many lengths, which NemoChonk cuts into groups of three digits from their end.
SPLITS += ["1 12 123 1234 12345678 x1234567.8901 \u0663\u0664\u0665\u0666 45\u0301678"]
# One token, a few, and more than the 64 that llama.cpp takes at once in a gated delta net.
LENGTHS = [1, 2, 5, 40, 80]


def post(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=60))


def tokens(text):
    return post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]


def scores(ids, vocab, letter):
    # The server leaves the scores out when it picks a token that is only a part of a character, so it has to pick a letter.
    # The scores are from before that.
    body = {"prompt": ids, "n_predict": 1, "n_probs": vocab, "logit_bias": [[letter, 1000]], "cache_prompt": False}
    top = post("/completion", body)["completion_probabilities"][0]["top_logprobs"]
    by_id = {t["id"]: round(t["logprob"], 5) for t in top}
    return [by_id[i] for i in range(vocab)]


def record(folder, model):
    args = ["-m", model, "--port", str(PORT), "-c", "1024", "-ngl", "0", "--device", "none", "--no-warmup", "-t", "2", "-fit", "off"]
    server = subprocess.Popen([f"{folder}/llama-server", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit(f"llama-server stopped while loading {model}")
                time.sleep(0.1)
        vocab = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models"))["data"][0]["meta"]["n_vocab"]
        ids = tokens(TEXT)
        *_, letter = tokens("a")
        return {"texts": [[t, tokens(t)] for t in SPLITS], "prompt": ids, "scores": [[n, scores(ids[:n], vocab, letter)] for n in LENGTHS]}
    finally:
        server.kill()
        server.wait()


llama, models, out, *names = sys.argv[1:]
with open(out, "w", newline="\n") as f:
    json.dump({name: record(llama, f"{models}/{name}.gguf") for name in names}, f, separators=(",", ":"))
    f.write("\n")
