import sys, subprocess
def run(prog):
    cells=[0]*30; p=0; res=[]; i=0; steps=0
    match={}; st=[]
    for j,c in enumerate(prog):
        if c=='[': st.append(j)
        elif c==']': k=st.pop(); match[k]=j; match[j]=k
    while i<len(prog):
        c=prog[i]; steps+=1
        if steps>4000: return None, steps
        if c=='>': p=(p+1)%30
        elif c=='<': p=(p-1)%30
        elif c=='+': cells[p]=(cells[p]+1)%27
        elif c=='-': cells[p]=(cells[p]-1)%27
        elif c=='.': res.append(' ' if cells[p]==0 else chr(64+cells[p]))
        elif c=='[' and cells[p]==0: i=match[i]
        elif c==']' and cells[p]!=0: i=match[i]
        i+=1
    return ''.join(res), steps
binary=sys.argv[1]; tot=0; bad=0
for k,s in enumerate(open('tests.txt').read().split('\n')[:24]):
    o=subprocess.run([binary],input=s+'\n',capture_output=True,text=True).stdout.strip()
    r,st=run(o); tot+=len(o)
    if r!=s: bad+=1; print('BAD',k+1,st)
    if len(sys.argv)>2: print(k+1,len(o))
print('total',tot,'bad',bad)
