import re
s=open('/home/user/Ail-LLM/src/llm/gnv_msl.ail').read()
d={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',s,re.S)}
H='#define NV_COOP 1\n#ifndef NV_HALF\n#define NV_HALF 0\n#endif\n'+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']
g=d['GNV_GEMM_MSL']
open('base.metal','w').write(H+g)
# ablations
a=g.replace('if (t < ntok) u[q] =','if (AB_X == 0 && t < ntok) u[q] =').replace('v = wp[c * 4];\n                uint s = sp[c >> 1];\n                uint m = (s >> 24) | (uint(tp[c >> 1]) << 8);',
 'v = uint2(uint(c), one); uint s = uint(c); uint m = one;\n if (AB_W == 0) { v = wp[c * 4]; s = sp[c >> 1]; m = (s >> 24) | (uint(tp[c >> 1]) << 8); }')
a=a.replace('if (k0 < 0) continue;','if (k0 < 0 || AB_M != 0) continue;')
assert a.count('AB_')==3
open('abl.metal','w').write('#ifndef AB_X\n#define AB_X 0\n#endif\n#ifndef AB_W\n#define AB_W 0\n#endif\n#ifndef AB_M\n#define AB_M 0\n#endif\n'+H+a)
open('two.metal','w').write(H+open('two.body').read())
