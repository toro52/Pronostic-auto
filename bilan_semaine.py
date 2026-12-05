import json,sys,urllib.request,re
sys.path.insert(0,'/mnt/project-files/hippisme'); from rapports_en_ligne import rapports
src=open('/mnt/project-files/hippisme/page_jour.py').read()
ns={}; exec("import math\n"+"\n".join(re.findall(r'(?ms)^def (?:lisibilite|outsiders|soutenus)\(c\):.*?(?=^\S)',src)),ns)
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=30))
tot={}; det=[]
def add(k,mise,gain):
    a=tot.setdefault(k,[0,0,0,0]);a[0]+=1;a[1]+=mise;a[2]+=gain;a[3]+=gain>0
# usage : python3 bilan_semaine.py 2026-11-09 2026-11-13 ...  (rapports appli PMU « e- », repli national)
for ds in sys.argv[1:]:
    J=json.load(open(f'/mnt/project-files/hippisme/data/predictions_jour/{ds}.json')); D=ds[8:]+ds[5:7]+ds[:4]
    for c in J['courses']:
        if 'chevaux' not in c: continue
        R,C=c['reunion'],c['num_course']
        div=rapports(D,R,C)
        if not div: continue
        sg=div.get('SIMPLE_GAGNANT',{}); sp=div.get('SIMPLE_PLACE',{}); d24=div.get('DEUX_SUR_QUATRE',{})
        if not sg: continue
        l=ns['lisibilite'](c); lab=l[0] if l else '?'
        o=[x['num'] for x in c['chevaux']]
        fav=min(c['chevaux'],key=lambda x:x.get('cote') or 999)['num']
        add('SG 1er choix',1,sg.get(str(o[0]),0)); add('SP 1er choix',1,sp.get(str(o[0]),0))
        add('SG favori',1,sg.get(str(fav),0)); add('SP favori',1,sp.get(str(fav),0))
        add('SP 1er choix '+lab,1,sp.get(str(o[0]),0))
        if d24 and lab.lower().startswith('lis'):
            k=[kk for kk in d24 if set(kk.split('-'))==set(map(str,o[:2]))]; add('2/4 lisibles',3,3*d24[k[0]] if k else 0)
        for x,lo,hi in ns['outsiders'](c):
            add('Oublié SG',1,sg.get(str(x['num']),0)); det.append(('oublié',ds,c['course'],x['num'],x.get('cote'),sg.get(str(x['num']),0)))
        for x in ns['soutenus'](c):
            if ds<'2026-11-05' and c.get('specialite') not in ('PLAT','TROT_MONTE'): continue
            add('Soutenu SG',1,sg.get(str(x['num']),0)); det.append(('soutenu',ds,c['course'],x['num'],x.get('cote'),x.get('excuse'),sg.get(str(x['num']),0)))
for d in det: print(d)
for k,(n,m,g,w) in sorted(tot.items()): print(f'{k:24s} n={n:4d} gagnés={w:3d} mise={m:5.0f} retour={g:7.2f} roi={100*(g/m-1):+.0f}%')
