import re
s=open('/home/user/Ail-LLM/src/llm/gnv_msl.ail').read()
d={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',s,re.S)}
d0=d
H='#define NV_COOP 1\n#ifndef NV_HALF\n#define NV_HALF 0\n#endif\n'+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']
# base.metal and abl.metal are the product of commit 0ed7260 and its ablations
H0=H
open('two.metal','w').write(H+open('two.body').read())
open('three.metal','w').write(H+open('three.body').read())
A='#define NV_COOP 1\n#define NV_HD 128\n#define NV_QKN 0\n'
open('att_new.metal','w').write(A+d['GNV_HEAD_MSL']+d['GNV_COOP_MSL']+d['GNV_PASS_MSL'])
# a decode step's products: one matrix of 6 bits added to the residual, one of 4 normed (q of a step), gate and up of 4 in one
for n,i,u,f in (('down',0,1,6),('q',1,0,4),('gu',1,2,4),('o',0,1,4),('head',1,0,6)):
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
# the product of commit 5b48e5d with parts left out, to see what each costs: AB_U the weights' arithmetic (their bits are stored as they
# are), AB_S the stores to threadgroup memory, AB_G the loads from the card's memory, AB_B the barrier of a step, AB_M the products
o=subprocess.run(['git','show','5b48e5d:src/llm/gnv_msl.ail'],capture_output=True,text=True,cwd='/home/user/Ail-LLM').stdout
d5={m[1]:m[2].replace('\\{','{').replace('\\\\','\\')+'\n' for m in re.finditer(r'(\w+_MSL) := """\n(.*?)\n"""',o,re.S)}
g=d5['GNV_GEMM_MSL']
def r(a,b,n=1):
    global g
    assert g.count(a)==n,(a,g.count(a)); g=g.replace(a,b)
g=''.join('#ifndef AB_%s\n#define AB_%s 0\n#endif\n'%(c,c) for c in 'USGBM')+g
g=g.replace('nv_st4(','AB_ST(')
r('    #define NV_U4(','''    #if AB_S
    #define AB_ST(p, y) ab += y;
    #else
    #define AB_ST(p, y) nv_st4(p, y);
    #endif
    #if AB_U
    #define NV_U4(v, s0, s1, s2, s3, m) half4(as_type<half2>(v & 0x3BFF3BFFu), as_type<half2>(v & 0x3BFF3BFFu))
    #else
    #define NV_U4(''')
r('half(NV_U(v, s3, m)))\n','half(NV_U(v, s3, m)))\n    #endif\n')
r('        half4 u[NV_Q * NV_J];','        half4 ab = half4(half(0.0f));\n        half4 u[NV_Q * NV_J];')
r('''            threadgroup_barrier(mem_flags::mem_threadgroup);
            int odd''','''    #if !AB_B
            threadgroup_barrier(mem_flags::mem_threadgroup);
    #endif
            int odd''')
r('            if (k1 < cols) {','            if (k1 < (AB_G ? 32 : cols)) {')
r('                for (int i = 0; i < NV_NI; i++) {\n                    NV_LDA','                for (int i = 0; i < (AB_M ? 0 : NV_NI); i++) {\n                    NV_LDA')
r('        // the results, each','        if (ab.x == half(7.0f) && ab.y + ab.z + ab.w == half(5.0f)) out[0] = NV_OT(ab.x);\n        // the results, each')
open('abl3.metal','w').write(H0+g)
# the app's product: the winner of r8 (16 bytes a read, a thread two rows)
open('four.metal','w').write(H0+d0['GNV_GEMM_MSL'])
# the same product with the scales worked out a step later than they are loaded, so that no step waits for memory
g=d5['GNV_GEMM_MSL']
r('    float fas[NV_J];\n    float fbs[NV_J];' if '\n    float fas' in g else '        float fas[NV_J];\n        float fbs[NV_J];','        uint rs[NV_J];\n        ushort rt[NV_J];\n        ushort rd[NV_J];\n        ushort rm[NV_J];')
r('''                    float fa = fas[j];
                    float fb = fbs[j];
''','''    #if NV_F == 4
                    float fa = nv_h(rd[j]) * float((rs[j] >> (6u * e)) & 63u) * 16.0f;
                    float fb = -fa - nv_h(rm[j]) * float((((rs[j] >> 24) | (uint(rt[j]) << 8)) >> (6u * e)) & 63u);
    #elif NV_F == 6
                    float fa = nv_h(rd[j]) * float(int(rs[j] << (24u - 8u * e)) >> 24) * 64.0f;
                    float fb = fa * -1.5f;
    #else
                    float fa = nv_h(rd[j]) * 256.0f;
                    float fb = fa * -1.5f;
    #endif
''')
a=g.index('                    uint s = sp[c >> 1];'); b=g.index('    #elif NV_F == 6\n                    v[j] = uint3'); g=g[:a]+'''                    rs[j] = sp[c >> 1];
                    rt[j] = tp[c >> 1];
                    rd[j] = dp[(c >> 4) * 8u];
                    rm[j] = dp[(c >> 4) * 8u + 4u];
'''+g[b:]
a=g.index('                    int si = int(sp[c]'); b=g.index('    #else',a); g=g[:a]+'''                    rs[j] = sp[c];
                    rd[j] = dp[(c >> 4) * 4u];
'''+g[b:]
a=g.index('                    fas[j] = nv_h(dp[(c >> 1)'); b=g.index('    #endif',a); g=g[:a]+'''                    rd[j] = dp[(c >> 1) * 4u];
'''+g[b:]
open('late.metal','w').write(H0+g)
