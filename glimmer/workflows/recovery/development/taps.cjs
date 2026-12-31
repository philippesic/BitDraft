const {chromium}=require(process.argv[2])
const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const scores={...require('../tap-replay/tap-01/scores.json'),...require('../tap-joint/joint-01/scores.json')}
;(async()=>{
 const b=await chromium.launch({executablePath:process.argv[3],args:['--disable-gpu']})
 try{
 for(const width of [340,728]){
 const p=await b.newPage({viewport:{width,height:700}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto(pathToFileURL(__dirname+'/../../whiteboard/glimmer-research/taps.html').href)
 let height=0,views=0
 for(const w of ['4','6']){
 await p.selectOption('#depth',w)
 for(const group of ['all','leaves','padded','long']){
 await p.selectOption('#prompt',group)
 for(const [k,key] of [['1','candidate'],['2','slot1'],['3','full']]){
 await p.selectOption('#metric',k)
 const expected=['raw','zero2','zero14','zero26','zero38','zero50','zero2_14','zero2_26','zero14_26','zero2_14_26'].map(a=>scores[a][w].totals[group][key])
 const st=await p.evaluate(()=>({fit:document.documentElement.scrollWidth<=innerWidth,values:Array.from(document.querySelectorAll('b'),x=>Number(x.textContent)),height:document.body.offsetHeight,deltas:Array.from(document.querySelectorAll('em'),x=>x.textContent)}))
 assert(st.fit)
 assert.deepEqual(st.values,expected)
 assert.deepEqual(st.deltas.slice(1).map(Number),expected.slice(1).map(x=>x-expected[0]))
 height=Math.max(height,st.height)
 views++
 }
 }
 }
 assert.deepEqual(errors,[])
 console.log(width,height,views,'views passed')
 }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
