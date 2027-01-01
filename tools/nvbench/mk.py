import re
s=open('/home/user/Ail-LLM/src/llm/gnv_msl.ail').read()
d={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',s,re.S)}
H='#define NV_COOP 1\n#ifndef NV_HALF\n#define NV_HALF 0\n#endif\n'+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']
# base.metal and abl.metal are the product of commit 0ed7260 and its ablations
open('two.metal','w').write(H+open('two.body').read())
open('three.metal','w').write(H+open('three.body').read())
A='#define NV_COOP 1\n#define NV_HD 128\n#define NV_QKN 0\n'
open('att_new.metal','w').write(A+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']+d['GNV_PASS_MSL'])
