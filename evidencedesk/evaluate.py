"""Reproduce retrieval and abstention metrics on a labeled, fictional demo set."""
from pathlib import Path
import json
from .engine import demo_index

def run_evaluation(filename="evaluation.json"):
    index=demo_index()
    cases=json.loads((Path(__file__).resolve().parent.parent/"demo"/filename).read_text())
    rows=[]; hits_bm=hits_hybrid=correct=abstained=0; known=sum(c["source"] is not None for c in cases)
    for c in cases:
        result=index.ask(c["question"])
        bm=index.retrieve(c["question"],k=3,hybrid=False)
        hy=index.retrieve(c["question"],k=3)
        match=lambda m: c["source"]==m.passage.source and c["contains"].lower() in m.passage.text.lower()
        if c["source"]:
            b=any(match(m) for m in bm); h=any(match(m) for m in hy)
            hits_bm+=b;hits_hybrid+=h
            ok=any(e["source"]==c["source"] and c["contains"].lower() in e["text"].lower() for e in result["evidence"])
            correct+=ok
        else:
            b=h=None;ok=result["status"]=="abstained";abstained+=ok
        rows.append({"question":c["question"],"expected":c["source"] or "Abstain","pass":bool(ok),"status":result["status"],"bm25_hit":b,"hybrid_hit":h})
    return {"document_count":len({p.source for p in index.passages}),"passage_count":len(index.passages),
      "questions":len(cases),"answerable":known,"unanswerable":len(cases)-known,
      "bm25_recall_at_3":round(hits_bm/known,3),"hybrid_recall_at_3":round(hits_hybrid/known,3),
      "evidence_success":round(correct/known,3),"abstention_accuracy":round(abstained/(len(cases)-known),3),
      "correct_answerable":correct,"correct_abstentions":abstained,"rows":rows}
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--challenge",action="store_true");p.add_argument("--regression",action="store_true");args=p.parse_args()
    print(json.dumps(run_evaluation("regression.json" if args.regression else "holdout.json" if args.challenge else "evaluation.json"),indent=2))
