import re
s=open('/home/user/Ail-LLM/src/llm/gnv_msl.ail').read()
d={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',s,re.S)}
d0=d
H='#define NV_COOP 1\n#ifndef NV_HALF\n#define NV_HALF 0\n#endif\n'+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']
# base.metal and abl.metal are the product of commit 0ed7260 and its ablations
open('two.metal','w').write(H+open('two.body').read())
open('three.metal','w').write(H+open('three.body').read())
A='#define NV_COOP 1\n#define NV_HD 128\n#define NV_QKN 0\n'
open('att_new.metal','w').write(A+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']+d['GNV_PASS_MSL'])
# a decode step's products: one matrix of 6 bits added to the residual, one of 4 normed (q of a step), gate and up of 4 in one
for n,i,u,f in (('down',0,1,6),('q',1,0,4),('gu',1,2,4),('o',0,1,4)):
    open('mv_%s.metal'%n,'w').write('#define NV_PP 0\n#define NV_IN %d\n#define NV_OUT %d\n'%(i,u)+''.join('#define NV_F%d %d\n'%(k,k==f) for k in (4,6,8))+d['GNV_HEAD_MSL']+d['GNV_MV_MSL'])
import subprocess
o=subprocess.run(['git','show','fda02cd:src/llm/gnv_msl.ail'],capture_output=True,text=True,cwd='/home/user/Ail-LLM').stdout
d={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',o,re.S)}
for n,i,u,f in (('down',0,1,6),('q',1,0,4),('gu',1,2,4),('o',0,1,4)):
    open('mvold_%s.metal'%n,'w').write('#define NV_PP 0\n#define NV_IN %d\n#define NV_OUT %d\n'%(i,u)+''.join('#define NV_F%d %d\n'%(k,k==f) for k in (4,6,8))+d['GNV_HEAD_MSL']+d['GNV_MV_MSL'])
# what the tensor cores reach by themselves: a SIMD group makes PK_NA strips of 16 tokens by PK_NB of 16 rows, with the
# tiles read again from threadgroup memory each step (PK_L 1) or kept in registers (0), summed in halves (PK_H 1) or floats;
# PK_W 1 also writes as much to threadgroup memory as a product's tiles of weights and inputs need. GT x GR = 1024 PK_NA PK_NB
open("peak.metal","w").write("#define NV_COOP 1\n"+d0["GNV_HEAD_MSL"]+d0["GNV_COOP_MSL"]+open("peak.body").read())
