exec(open('flow.py').read().split('items=[]')[0])
addr='http://127.0.0.1:7313/board'
r=url.urlopen(addr)
boards=json.load(r)
for page in boards:
    if not page.get('flow'):continue
    for o in page['items']:
        if o.get('id')=='join':o.update(x=-55,w=305)
        if o.get('id')=='slots':o['text']='Draft block\nt · t+1 · t+2 · t+3\nA   ·   M   ·   M   ·   M'
        if o.get('id')=='pred':o['text']='Parallel proposals\nŷ₁      ·      ŷ₂      ·      ŷ₃'
        if o.get('a')=='skip1' and o.get('b')=='skip2':o['route']=[[-233,810],[-233,1366]]
        if o.get('a')=='x' and o.get('b')=='skip1':o['route']=[[245,268],[245,810]]
items=[]
node('R',0,0,366,0,'After attention · residual R|4 slots × 2,560 channels')
node('rms',0,108,310,0,'RMSNorm|Normalize each slot separately')
node('g',-111,248,206,2,'Gate input A8|Channel gain|Clip · round|−127 … +127')
node('u',111,248,206,2,'Up input A8|Channel gain|Clip · round|−127 … +127')
node('G',-111,388,206,2,'Binary gate|2,560 → 9,216|Scale + midpoint')
node('U',111,388,206,2,'Binary up|2,560 → 9,216|Scale + midpoint')
node('s',-111,496,180,2,'SiLU(gate)')
node('p',0,610,346,2,'⊙  Multiply channel by channel|SiLU(gate) × up → 4 × 9,216')
node('q',0,728,370,2,'Down input A8|Apply gain, clip and round again')
node('D',0,854,386,2,'Binary down · 9,216 → 2,560|Each row stores signs, scale and offset|Weight = scale × sign + midpoint')
node('res',0,986,360,0,'＋  Add R to the down projection|Output → 4 × 2,560')
node('finish',0,1112,396,3,'Next layer or final RMSNorm|3 binary projections × 6 layers|18 weight matrices · 424,673,280 signs')
edge('R','rms')
for a,b,x in [('g','G',-111),('u','U',111)]:
    edge('rms',a,2,[x,164])
    edge(a,b,2)
edge('G','s',2)
edge('s','p',2,[-111,549])
edge('U','p',2,[111,549])
chain('p q D res',2)
edge('R','res',0,[-242,0],[-242,986])
edge('res','finish',3)
boards.append(dict(name='03  /  Inside the binary MLP',flow=True,items=items))
payload=json.dumps(boards,ensure_ascii=False).encode()
print(url.urlopen(url.Request(addr,payload,{'If-Match':r.headers['ETag'],'Content-Type':'application/json'})).status)
