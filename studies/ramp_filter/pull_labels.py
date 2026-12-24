"""Pull every public city's CurbRamp labels from the Project Sidewalk API into one compact table.

One request at a time, tagged utm_source=team. Rows are keyed on (city, label_id): label_id alone repeats
across cities. Output (git-ignored): <out>/labels_<type>.csv.gz and <out>/pull_<type>.json (url, time, sha256, rows).

Usage: python pull_labels.py OUT_DIR [CurbRamp|NoCurbRamp]
"""
import csv, gzip, hashlib, io, json, pathlib, sys, time, urllib.request

UA = "sidewalk-auto-labeler ramp_filter (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)"
AI = "51b0b927-3c8a-45b2-93de-bd878d1e5cf4"
KEEP = ["label_id", "label_source", "pano_id", "pano_source", "severity", "tags", "description", "time_created",
        "region_id", "image_capture_date", "pano_x", "pano_y", "pano_width", "pano_height", "camera_heading",
        "camera_pitch", "camera_roll", "latitude", "longitude", "ai_label.model_id", "ai_label.confidence",
        "ai_assessment.validation_result", "ai_assessment.validation_confidence"]


def get(url):
    for wait in (0, 15, 60):
        time.sleep(wait)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=600).read()
        except Exception as e:
            err = e
    raise err


def main(out, ltype="CurbRamp"):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10**9)
    cities = json.loads(get("https://sidewalk-teaneck.cs.washington.edu/v3/api/cities?utm_source=team"))["cities"]
    log = []
    with gzip.open(out / f"labels_{ltype}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label_uid", "city", "country", "ai", *KEEP, "votes", "comments"])
        for c in cities:
            if c["visibility"] != "public" or not c.get("url"):
                continue
            url = f"{c['url']}/v3/api/rawLabels?labelType={ltype}&filetype=csv&utm_source=team"
            raw = get(url)
            seen = set()
            for r in csv.DictReader(io.StringIO(raw.decode())):
                uid = f"{c['city_id']}:{r['label_id']}"
                assert uid not in seen, uid
                seen.add(uid)
                votes = [[v["user_id"], v["validation"], v["validator_type"]] for v in json.loads(r["validations"] or "[]")]
                w.writerow([uid, c["city_id"], c["country_id"], int(r["user_id"] == AI), *[r[k] for k in KEEP],
                            json.dumps(votes), r["comments"] if r["comments"] != "[]" else ""])
            log.append(dict(city=c["city_id"], url=url, rows=len(seen), sha256=hashlib.sha256(raw).hexdigest(),
                            fetched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            print(c["city_id"], len(seen), flush=True)
            time.sleep(1)
    (out / f"pull_{ltype}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
