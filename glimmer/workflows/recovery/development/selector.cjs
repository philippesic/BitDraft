const {chromium}=require(process.argv[2])
const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const {readFileSync}=require('node:fs')
const index=require('../selector-cuda/index.json')
;(async()=>{
 const b=await chromium.launch({executablePath:process.argv[3],args:['--disable-gpu']})
 try{
 for(const width of [340,728]){
 const p=await b.newPage({viewport:{width,height:700}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto(pathToFileURL(__dirname+'/../../whiteboard/glimmer-research/selector.html').href)
 let height=0, views=0
 for(const [model,arm] of [['Raw','replay-01/raw'],['Step 1','replay-03/candidate'],['Step 2','replay-01/candidate']]){
 const rows=readFileSync(__dirname+'/../candidate-replay/'+arm+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
 await p.selectOption('#model',model)
 for(const depth of [3,5]){
 await p.selectOption('#depth',String(depth))
 for(const group of ['all','leaves','long','padded']){
 await p.selectOption('#stream',group)
 let expected=[0,0,0],n=0
 for(const r of rows){
 const stream=r.key.split('-')[0]
 if((group!=='all'&&group!==stream)||r.width!==depth+1)continue
 const y=index[stream].entries[r.key].labels
 n++
 for(let k=1;k<=depth;k++){
 const test=y.slice(0,k)
 expected[0]+=test.every((v,j)=>v===r.unary[j])
 expected[1]+=test.every((v,j)=>v===r.selector[j])
 expected[2]+=test.every((v,j)=>r.candidates[j].includes(v))
 }
 }
 const st=await p.evaluate(()=>({fit:document.documentElement.scrollWidth<=innerWidth,values:Array.from(document.querySelectorAll('b'),x=>Number(x.textContent)),height:document.body.offsetHeight, lengths:Array.from(document.querySelectorAll('i'),x=>x.offsetWidth/x.parentNode.offsetWidth)}))
 assert(st.fit)
 assert.deepEqual(st.values,expected)
 assert(st.lengths.every((v,i)=>Math.abs(v-expected[i]/(n*depth))<0.009))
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
