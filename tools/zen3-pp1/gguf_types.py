import sys, struct, collections
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',20:'IQ4_NL',23:'IQ4_XS',30:'BF16'}
f=open(sys.argv[1],'rb'); f.read(4); v,=struct.unpack('<I',f.read(4)); nt,nk=struct.unpack('<QQ',f.read(16))
def rs(): n,=struct.unpack('<Q',f.read(8)); return f.read(n).decode('utf8','replace')
def rv(t):
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t==8: return rs()
    if t==9:
        at,=struct.unpack('<I',f.read(4)); n,=struct.unpack('<Q',f.read(8))
        for _ in range(n): rv(at)
        return None
    return f.read(sz[t])
for _ in range(nk): rs(); t,=struct.unpack('<I',f.read(4)); rv(t)
c=collections.Counter(); w=collections.Counter()
for _ in range(nt):
    name=rs(); nd,=struct.unpack('<I',f.read(4)); dims=struct.unpack('<%dQ'%nd,f.read(8*nd)); t,=struct.unpack('<I',f.read(4)); f.read(8)
    n=1
    for d in dims: n*=d
    k=name.split('.')[-2] if name.startswith('blk') else name
    c[(k,T.get(t,t))]+=1; w[T.get(t,t)]+=n
print(sorted(c.items())); print({k:round(v/1e6) for k,v in w.items()})
