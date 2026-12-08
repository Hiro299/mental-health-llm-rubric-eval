import json
import time
import urllib.request
from pathlib import Path
import pandas as pd

MODEL = "qwen2.5:7b"
INPUT_CSV = "sample_1000.csv"
OUTPUT_CSV = "results_1000.csv"

df = pd.read_csv(INPUT_CSV).reset_index(drop=True)
out_path = Path(OUTPUT_CSV)

if out_path.exists():
    done_df = pd.read_csv(out_path)
    done_ids = set(done_df["row_id"].tolist())
    rows = done_df.to_dict("records")
else:
    done_ids = set()
    rows = []

start_time = time.time()
total = len(df)

for idx, row in df.iterrows():
    if idx in done_ids:
        continue

    prompt = f"""Read the following post and choose the single most appropriate mental health status label.

Allowed labels:
- Anxiety
- Bipolar
- Depression
- Normal
- Personality disorder
- Stress
- Suicidal

Respond ONLY with valid JSON in this exact format:
{{"predicted_status": "<one allowed label>", "reason": "<short explanation in 1-2 sentences>"}}

Post:
{row["statement"]}"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    pred_status = "PARSE_ERROR"
    reason = ""
    raw_resp = ""

    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        raw_resp = res.get("response", "").strip()
        parsed = json.loads(raw_resp)
        pred_status = str(parsed.get("predicted_status", "")).strip()
        reason = str(parsed.get("reason", "")).strip()
    except Exception as e:
        reason = f"ERROR: {e}"

    rows.append({
        "row_id": idx,
        "true_status": row["status"],
        "predicted_status": pred_status,
        "reason": reason,
        "raw_response": raw_resp,
        "statement": row["statement"],
    })

    if len(rows) % 25 == 0 or idx == total - 1:
        pd.DataFrame(rows).to_csv(out_path, index=False)
        elapsed = time.time() - start_time
        print(f"進捗: {len(rows)}/{total} 件完了 ({elapsed:.1f}秒経過)")

print("全件完了 ->", OUTPUT_CSV)
