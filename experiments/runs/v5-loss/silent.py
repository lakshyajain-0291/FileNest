import json,glob,sys
for d in sorted(glob.glob(sys.argv[1]+"/2026*")):
    s=x=inc=sil=mis=0
    for l in open(d+"/ops.jsonl"):
        r=json.loads(l)
        if r["op"]!="search" or not r["ok"]: continue
        s+=1; m=len(r["missing"] or [])
        if r["complete"] and m==0: x+=1
        elif not r["complete"]: inc+=1; mis+=(m>0)
        else: sil+=1
    print("%-28s search=%d exact=%d incomplete=%d (truly_missed=%d) SILENT=%d"%(d.split("/")[-1],s,x,inc,mis,sil))
