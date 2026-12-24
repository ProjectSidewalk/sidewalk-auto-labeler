"""Shared label rules. Votes by the AI account never count; keys are (city, label_id) via label_uid."""
import json, os
import pandas as pd

# project leads' user ids, from the environment (LEADS=id,id) so no named account sits in the code
LEADS = set(filter(None, os.environ.get("LEADS", "").split(",")))


def load(path):
    d = pd.read_csv(path, dtype={"pano_id": str}, low_memory=False)
    assert d.label_uid.is_unique
    v = d.votes.map(json.loads)
    human = v.map(lambda s: [x for x in s if x[2] != "AI"])
    d["agree"] = human.map(lambda s: sum(x[1] == "Agree" for x in s))
    d["disagree"] = human.map(lambda s: sum(x[1] == "Disagree" for x in s))
    d["lead_agree"] = human.map(lambda s: sum(x[1] == "Agree" and x[0] in LEADS for x in s))
    d["lead_disagree"] = human.map(lambda s: sum(x[1] == "Disagree" and x[0] in LEADS for x in s))
    net = d.agree - d.disagree
    d["cls"] = "open"
    d.loc[(net >= 2) | ((d.lead_agree > 0) & (d.disagree == 0)), "cls"] = "confirmed"
    d.loc[(net <= -2) | ((d.lead_disagree > 0) & (d.agree == 0)), "cls"] = "rejected"
    return d
