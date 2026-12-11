I=input
_,_,_,e,x,_,_,m=map(int,I().split())
d={e:x}
for _ in[0]*m:a,b=map(int,I().split());d[a]=b
while 1:a,b,c=I().split();b=int(b);t=d.get(int(a),b);print("BLOCK"if(b-t)*(c<"M"or-1)<0else"WAIT")
